// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compile-time canonical option declarations for partial canonical owners.
//!
//! One `canonical_options!` block per partial canonical owner declares every
//! mechanical surface of each option from a single owner-local input: the
//! private Clap DTO fragment, the closed Config-v2 partial-field decoder
//! fragment, the typed owner overlay constructor, the deterministic descriptor
//! inventory, and descriptor test cases for the common harness. Defaults,
//! validation bodies, `Auto` detection, selectors, and materialization remain
//! handwritten named Rust functions.
//!
//! The crate is syntax-only: it links no `aiperf-*` crate, no runtime, and no
//! generator. Expansions refer to the declaring crate's own modules through
//! `crate::` paths, which the consumer (or a compile-time fixture) supplies.
//! Shared vocabulary resolves through the wrapper-supplied authoring and model
//! module paths, preserving hygiene when the owner moves into another crate.
//!
//! Declared validators take the authored value by reference
//! (`fn(&T) -> anyhow::Result<()>`); the generated surfaces bind by
//! reference and clone only the one value that moves into an overlay or a
//! resolved field, so non-`Copy` authored types compile unchanged.
//!
//! A `value`-shaped CLI flag declared with an `Option<T>` authored type pins
//! `num_args = 1`: the fragment field is `Option<Option<T>>`, which Clap
//! would otherwise infer as an optional-value flag whose bare spelling
//! authors an explicit absent value and silently overrides a YAML-authored
//! one.
//!
//! A value-taking CLI surface may declare `allow_hyphen_values = true` for
//! flags whose value grammar includes leading-hyphen spellings (negative
//! numbers); it maps to the clap attribute verbatim and is rejected on a
//! `switch` surface, which authors no values.
//!
//! A declaration whose resolved model field skip-serializes its default
//! (e.g. `Runtime.ui` omits `simple` from the protocol-v2 wire) carries the
//! bare key `wire_omits_default`: the generated omission test then asserts
//! the wire projection is absent and decodes the enclosing wire section into
//! the resolved model to prove the declared default still materializes,
//! rather than comparing the serialized default against a wire value the
//! model never emits. Flat leaves only; requires `absence = default(fn)`.
//!
//! Declare one block per module per owner: generated item names derive from
//! the owner, so a second block for the same owner in one module fails as a
//! duplicate definition.
//!
//! A canonical YAML key is either flat (`sketch`) or exactly one section deep
//! (`steadyState.fraction`). A dotted key generates a closed nested fragment
//! struct per section, a section field on the owner's top-level fragment, and
//! a section-grouped apply: a present section materializes its resolved
//! default even when every leaf is omitted, so `steadyState: {}` authors the
//! section default exactly as the hand-written decoders did. Deeper nesting
//! is rejected at declaration time; no resolved owner model needs it yet.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "proc-macro code: a panic is a compile error at the use site"
)]

mod cli_fragment;
mod list;

use proc_macro::TokenStream;
use quote::{format_ident, quote};
use syn::{
    Attribute, Data, DeriveInput, Expr, ExprLit, ExprPath, Fields, GenericArgument, Ident, Lit,
    LitBool, LitChar, LitStr, Meta, MetaList, MetaNameValue, PathArguments, Result, Token, Type,
    bracketed,
    parse::{Parse, ParseStream},
    parse_macro_input,
    punctuated::Punctuated,
    spanned::Spanned,
};

/// Declare the mechanical surfaces of one partial owner's canonical options.
///
/// The optional `fallible_overlays;` header item makes the generated
/// `overlays()` return `anyhow::Result`, for an owner whose `construct`
/// constructors are parsing contracts that can refuse a value.
///
/// The optional `decode_surface;` header item (after `owner`) attaches the
/// `ConfigDecodeKeys` derive to the generated YAML fragment, registering it
/// in `aiperf_workloads::resolve::options`'s Config-v2 decode-surface registry
/// so the option-surface parity gate's decode-tree walk enumerates the
/// canonical keys. Only `aiperf-workloads` and `aiperf` set it. The emitted
/// derive names the registry module as its slice owner:
/// `decode_surface = <path>;` names it, bare `decode_surface;` names the
/// declaring crate's `crate::option_surface`.
///
/// The optional `generated_cases;` header item (in any order relative to
/// `decode_surface;`, `fallible_overlays;` and `generated_tests(...)`, but
/// before any `group(...)` or `section(...)` item)
/// emits the generated descriptor tests as harness-driven cases instead of
/// `#[test]` functions: each case stays in the declaring module (so it still
/// names that module's private defaults, validators and transforms), the
/// harness calls resolve through `<module>::harness`, and the block exposes
/// `canonical_option_generated_cases::cases()` (of `<module>::GeneratedOptionCase`)
/// under `#[cfg(any(test, feature = "<feature>"))]`: the declaring crate's own
/// unit tests compile the cases, and a dependent sees them through the
/// declaring crate's `<feature>`, exactly like every other test-only item. The
/// declaring crate therefore gates its `<module>` the same way. The header
/// takes the defaults `module = crate::generated_cases, feature = "test-util"`
/// and accepts either as `generated_cases(module = <path>, feature = "<name>");`.
/// A crate whose owners cannot reach the profile compiler (it sits below it)
/// declares this, and the compiler's crate runs the cases.
///
/// ```ignore
/// canonical_options! {
///     owner = endpoint;
///     decode_surface;
///
///     #[option(
///         cli(long = "request-timeout-seconds", help = "...", validate = validate_cli),
///         yaml(canonical = "timeout", aliases = ["timeoutSeconds"]),
///         absence = default(default_timeout_seconds),
///         validate = validate_timeout_seconds,
///         auto = forbidden,
///         samples(
///             cli_valid = ["5"],
///             cli_invalid = ["0"],
///             yaml_valid = ["30"],
///             yaml_invalid = ["-1"],
///         ),
///     )]
///     timeout_seconds: f64;
/// }
/// ```
#[proc_macro]
pub fn canonical_options(input: TokenStream) -> TokenStream {
    let invocation = parse_macro_input!(input as OwnedOptions);
    let result = if list::is_list_owner(&invocation.owner) {
        syn::parse2::<list::ListBlock>(invocation.body).and_then(|block| {
            let root = block.options_root.clone();
            list::expand(
                block,
                &invocation.owner_path,
                &invocation.model_path,
                &invocation.env_error_path,
            )
            .map(|tokens| rebase_options_paths(tokens, root.as_ref()))
        })
    } else {
        syn::parse2::<CanonicalOptionsBlock>(invocation.body).and_then(|block| {
            let root = block.options_root.clone();
            expand(
                block,
                &invocation.owner_path,
                &invocation.model_path,
                &invocation.env_error_path,
            )
            .map(|tokens| rebase_options_paths(tokens, root.as_ref()))
        })
    };
    result
        .unwrap_or_else(|error| error.into_compile_error())
        .into()
}

/// The owning declarative wrapper supplies a hygienic path before the declaration.
struct OwnedOptions {
    owner_path: syn::Path,
    model_path: syn::Path,
    env_error_path: syn::Path,
    owner: Ident,
    body: proc_macro2::TokenStream,
}

impl Parse for OwnedOptions {
    fn parse(input: ParseStream) -> Result<Self> {
        let key: Ident = input.parse()?;
        if key != "owner_path" {
            return Err(syn::Error::new(
                key.span(),
                "expected `owner_path = <path>;` from the owning wrapper",
            ));
        }
        input.parse::<Token![=]>()?;
        let owner_path = input.parse()?;
        input.parse::<Token![;]>()?;
        let key: Ident = input.parse()?;
        if key != "model_path" {
            return Err(syn::Error::new(
                key.span(),
                "expected `model_path = <path>;` from the owning wrapper",
            ));
        }
        input.parse::<Token![=]>()?;
        let model_path = input.parse()?;
        input.parse::<Token![;]>()?;
        let key: Ident = input.parse()?;
        if key != "env_error_path" {
            return Err(syn::Error::new(
                key.span(),
                "expected `env_error_path = <path>;` from the owning wrapper",
            ));
        }
        input.parse::<Token![=]>()?;
        let env_error_path = input.parse()?;
        input.parse::<Token![;]>()?;
        let header = input.fork();
        let key: Ident = header.parse()?;
        if key != "owner" {
            return Err(syn::Error::new(key.span(), "expected `owner = <ident>;`"));
        }
        header.parse::<Token![=]>()?;
        let owner = header.parse()?;
        let body = input.parse()?;
        Ok(Self {
            owner_path,
            model_path,
            env_error_path,
            owner,
            body,
        })
    }
}

/// Static per-owner expansion facts. The macro crate deliberately knows the
/// closed set of partial canonical owners so an invalid owner fails at
/// declaration time instead of surfacing as an unresolved generated path.
struct OwnerSpec {
    /// The owner's `OptionPath` prefix (`benchmark.endpoint`; empty for the
    /// document root). Each declared option's path is this prefix plus the
    /// snake_case segments of its canonical YAML key (or, for a CLI-only
    /// option, its field name).
    path_prefix: &'static str,
    args_struct: &'static str,
    yaml_struct: &'static str,
    inventory: &'static str,
    apply_param: &'static str,
    /// The overlay shape the owner's options construct (see `OverlayShape`).
    overlay: OverlayShape,
    resolved_ty: proc_macro2::TokenStream,
    wire_prefix: &'static [&'static str],
    /// Whether the generated YAML apply wraps each authored value in
    /// `AuthoredValue::Explicit(..)`: the root owner's resolved fields carry
    /// per-field provenance (`AuthoredValue<Option<T>>` on
    /// `PartialCanonicalRun`), while the endpoint and metrics owners'
    /// resolved fields are plain values assigned directly.
    yaml_apply_authored: bool,
    /// Whether the generated CLI overlay constructors wrap each authored
    /// value in `AuthoredValue::Explicit(..)`: the endpoint and root owners'
    /// overlay variants carry per-option provenance (`AuthoredValue<T>`),
    /// while the metrics owner's `MetricsOverlay` variants carry plain
    /// payloads — the hand-owned environment layer in `crate::config_env`
    /// constructs them directly and must keep compiling unchanged.
    cli_overlay_authored: bool,
    /// Test-harness compiler for YAML-authored samples, and the indent its
    /// spliced body lines carry: endpoint bodies splice four-space-indented
    /// under `benchmark.endpoint`; metrics bodies splice four-space-indented
    /// under `benchmark.metrics`; artifacts bodies splice four-space-indented
    /// under `benchmark.artifacts`; benchmark bodies splice two-space-indented
    /// directly under `benchmark`; root bodies splice unindented at the
    /// Config-v2 document root.
    test_yaml_harness: &'static str,
    test_yaml_indent: &'static str,
    /// Test-harness compiler for CLI-authored samples. Most owners compile
    /// through `compile_cli`; owners whose flags are gated on other authored
    /// input name a harness that supplies the gate's prerequisite.
    test_cli_harness: &'static str,
    /// Raw document harness a `group(...)` declaration's YAML policy pins
    /// compile through (the two-stage capture decode at the Config-v2
    /// boundary). Distinct from `test_yaml_harness`: that harness compiles
    /// per-leaf bodies and may inject the baseline the generated per-leaf
    /// tests need, while the group-policy YAML pins compile whole raw
    /// sections so the policy under test — not the harness — decides
    /// acceptance. `None` for an owner that declares no `group(...)`.
    test_document_harness: Option<&'static str>,
}

/// The overlay shape an owner's options construct.
enum OverlayShape {
    /// A per-option enum wrapped in a `CanonicalOverlay` sum variant:
    /// `CanonicalOverlay::Sum(OwnerOverlay::Variant(value))`.
    PerOptionEnum {
        sum_variant: &'static str,
        overlay_enum: &'static str,
    },
    /// A top-level `CanonicalOverlay` variant constructed directly. Document-
    /// root options overlay the run envelope itself, so there is no owner
    /// overlay enum between `CanonicalOverlay` and the variant.
    /// `variant_prefix` prefixes the derived CamelCase variant name: the
    /// document root's variants stay unprefixed (`RandomSeed`), while the
    /// server_metrics owner's variants carry the `ServerMetrics` prefix
    /// (`ServerMetricsUrls`) so they do not collide with the root owner's
    /// unprefixed variants on the shared `CanonicalOverlay` enum.
    DirectVariant { variant_prefix: &'static str },
    /// A direct top-level `CanonicalOverlay` variant like `DirectVariant`
    /// (the CLI side is identical), but the resolved field is a
    /// `RootNode<T>` config/CLI replacement-root pair: the generated YAML
    /// apply assigns the authored value into the field's `config` slot
    /// (`config.<field>.config = Some(value)`), which resolves under a
    /// CLI-authored `cli` slot at materialize time, instead of assigning the
    /// field itself. `variant_prefix` prefixes the derived CamelCase variant
    /// name exactly as `DirectVariant`'s does. Nested YAML fields require a
    /// declared section: its apply targets the config slot, or emits a
    /// document-section operation when the owner is operation-native.
    RootNode { variant_prefix: &'static str },
    /// No plan overlay: the owner is profile-compilation policy that reads
    /// its CLI side from the generated fragment fields, so the block emits
    /// no `overlays()` constructor.
    None,
}

/// The generated field-operation enum of an owner whose plain options'
/// overlay plumbing is generated (each plain option's variant, apply, and
/// wire store), or `None` while the owner keeps a hand overlay enum.
fn generated_ops_enum(owner: &Ident) -> Option<Ident> {
    match owner.to_string().as_str() {
        "endpoint" => Some(format_ident!("EndpointOp")),
        "metrics" => Some(format_ident!("MetricsOp")),
        "artifacts" => Some(format_ident!("ArtifactsOp")),
        "otel" => Some(format_ident!("OtelOp")),
        "mlflow" => Some(format_ident!("MlflowOp")),
        "wandb" => Some(format_ident!("WandbOp")),
        "runtime" => Some(format_ident!("RuntimeOp")),
        "accuracy" => Some(format_ident!("AccuracyOp")),
        "benchmark" => Some(format_ident!("BenchmarkOp")),
        "content_server" => Some(format_ident!("ContentServerOp")),
        _ => None,
    }
}

/// The YAML-layer emission of one flat plain leaf of an owner that
/// [`yaml_emits_operations`]: validate the authored value and push the
/// owner's generated field operation, paired with the authored key. Reuses
/// the operation the CLI pass generated, or generates it for a YAML-only
/// leaf. `None` keeps the leaf on the resolved-base apply (a CLI surface
/// whose operation is not the plain one, or a store outside `run.cfg`).
#[allow(clippy::too_many_arguments)]
fn yaml_operation_segment(
    owner_path: &syn::Path,
    spec: &OwnerSpec,
    owner: &Ident,
    ops_enum: Option<&Ident>,
    option: &OptionDecl,
    canonical: &LitStr,
    stored_value: &proc_macro2::TokenStream,
    op_fields: &mut std::collections::BTreeSet<String>,
    op_variants: &mut Vec<proc_macro2::TokenStream>,
    op_apply_arms: &mut Vec<proc_macro2::TokenStream>,
    op_wire_arms: &mut Vec<proc_macro2::TokenStream>,
) -> Option<proc_macro2::TokenStream> {
    if !yaml_emits_operations(owner) || option.wire_derived.is_some() {
        return None;
    }
    let field = &option.field;
    let cfgs = &option.cfgs;
    let ty = &option.ty;
    let validate = &option.validate;
    let variant = variant_ident(field);
    let key = LitStr::new(
        &format!("{}.{}", spec.path_prefix, canonical.value()),
        canonical.span(),
    );
    // An owner without generated field operations constructs the direct
    // `CanonicalOverlay` variant its plain CLI surface constructs.
    let Some(ops) = ops_enum else {
        let cli = option.cli.as_ref()?;
        let plain_cli = matches!(spec.overlay, OverlayShape::DirectVariant { .. })
            && cli.variant.is_none()
            && cli.pack.is_none()
            && cli.label.is_none()
            && cli.construct.is_none()
            && cli.field.is_none()
            && cli.authored.is_none()
            && option.cli_fold.is_none()
            && option.fold_into.is_none();
        if !plain_cli {
            return None;
        }
        let payload = if spec.cli_overlay_authored {
            quote!(#owner_path::value::AuthoredValue::Explicit(#stored_value))
        } else {
            stored_value.clone()
        };
        let construction = overlay_construction(spec, field, &variant, payload, None);
        return Some(quote! {
            #(#cfgs)*
            if let ::std::option::Option::Some(value) = &self.#field {
                #validate(value)?;
                operations.push((#key, #construction));
            }
        });
    };
    let switch = option
        .cli
        .as_ref()
        .is_some_and(|cli| cli.shape == CliShape::Switch);
    // The payload shape must match the variant the CLI pass generated: an
    // authored owner's `AuthoredValue<ty>`, a RootNode owner's bare value,
    // or the inner value of a switch/vector `Option<T>`.
    let authored =
        spec.cli_overlay_authored && option.cli.as_ref().is_none_or(|cli| cli.authored.is_none());
    if !op_fields.contains(&field.to_string()) {
        if option.cli.is_some() {
            return None;
        }
        let (variant_def, apply_arm, wire_arm) = plain_op(
            owner_path, spec, field, &variant, ty, cfgs, authored, switch,
        )?;
        op_variants.push(variant_def);
        op_apply_arms.push(apply_arm);
        op_wire_arms.push(wire_arm);
        op_fields.insert(field.to_string());
    }
    let field_variant = match &spec.overlay {
        OverlayShape::RootNode { .. } => {
            format_ident!("{}", ops.to_string().trim_end_matches("Op"))
        }
        _ => format_ident!("Field"),
    };
    let push = |payload: proc_macro2::TokenStream| {
        let construction = overlay_construction(
            spec,
            field,
            &field_variant,
            quote!(#ops::#variant(#payload)),
            None,
        );
        quote!(operations.push((#key, #construction));)
    };
    let inner_payload = !authored
        && !matches!(spec.overlay, OverlayShape::RootNode { .. })
        && option_inner_type(ty).is_some_and(|inner| switch || vec_inner_type(inner).is_some());
    let emission = if authored {
        push(quote!(#owner_path::value::AuthoredValue::Explicit(#stored_value)))
    } else if inner_payload {
        let pushed = push(quote!(inner));
        quote! {
            if let ::std::option::Option::Some(inner) = #stored_value {
                #pushed
            }
        }
    } else {
        push(stored_value.clone())
    };
    Some(quote! {
        #(#cfgs)*
        if let ::std::option::Option::Some(value) = &self.#field {
            #validate(value)?;
            #emission
        }
    })
}

/// Owners whose plain YAML leaves emit their generated field operation into
/// the plan's YAML layer instead of storing into a resolved base (the
/// `DocumentSection` whole-section residue still applies onto the base).
fn yaml_emits_operations(owner: &Ident) -> bool {
    matches!(
        owner.to_string().as_str(),
        "metrics"
            | "root"
            | "server_metrics"
            | "runtime"
            | "otel"
            | "wandb"
            | "mlflow"
            | "artifacts"
            | "benchmark"
            | "endpoint"
            | "accuracy"
            | "content_server"
    )
}

/// One plain option's generated field operation: its variant, its apply arm
/// onto the owner's resolved section, and its wire-store arm. An authored
/// owner's payload is `AuthoredValue<ty>` (Explicit assigns, Absent keeps,
/// Auto refuses); a bare owner's payload assigns directly, `Some`-wrapping a
/// declared `Option<T>` whose CLI payload is the inner value (a switch's
/// `bool`, or a vector surface's `Vec`). A RootNode owner stores into the
/// field's `cli` slot. `None` when the owner stores below no `run.cfg`
/// section.
#[allow(clippy::too_many_arguments)]
fn plain_op(
    owner_path: &syn::Path,
    spec: &OwnerSpec,
    field: &Ident,
    variant: &Ident,
    ty: &Type,
    cfgs: &[Attribute],
    authored: bool,
    switch: bool,
) -> Option<(
    proc_macro2::TokenStream,
    proc_macro2::TokenStream,
    proc_macro2::TokenStream,
)> {
    let prefix = spec.wire_prefix.strip_prefix(&["run", "cfg"][..])?;
    let wire = LitStr::new(
        &prefix
            .iter()
            .copied()
            .chain([field.to_string().as_str()])
            .collect::<Vec<_>>()
            .join("."),
        field.span(),
    );
    let apply_param = spec.apply_param;
    let (payload, store) = if authored {
        let message = LitStr::new(
            &format!("{apply_param} {field} does not support automatic detection"),
            field.span(),
        );
        (
            quote!(#owner_path::value::AuthoredValue<#ty>),
            quote! {
                match value {
                    #owner_path::value::AuthoredValue::Explicit(value) => {
                        target.#field = value;
                    }
                    #owner_path::value::AuthoredValue::Absent => {}
                    #owner_path::value::AuthoredValue::Auto => ::anyhow::bail!(#message),
                }
                ::std::result::Result::Ok(())
            },
        )
    } else if matches!(spec.overlay, OverlayShape::RootNode { .. }) {
        (
            quote!(#ty),
            quote!(target.#field.cli = ::std::option::Option::Some(value);),
        )
    } else if let Some(inner) =
        option_inner_type(ty).filter(|inner| switch || vec_inner_type(inner).is_some())
    {
        (
            quote!(#inner),
            quote!(target.#field = ::std::option::Option::Some(value);),
        )
    } else {
        (quote!(#ty), quote!(target.#field = value;))
    };
    Some((
        quote! {
            #(#cfgs)*
            #variant(#payload),
        },
        quote! {
            #(#cfgs)*
            Self::#variant(value) => { #store }
        },
        quote! {
            #(#cfgs)*
            Self::#variant(_) => #wire,
        },
    ))
}

fn owner_spec(owner: &Ident) -> Result<OwnerSpec> {
    if owner == "endpoint" {
        Ok(OwnerSpec {
            path_prefix: "benchmark.endpoint",
            args_struct: "CanonicalEndpointArgs",
            yaml_struct: "CanonicalEndpointYaml",
            inventory: "ENDPOINT_CANONICAL_OPTIONS",
            apply_param: "endpoint",
            overlay: OverlayShape::PerOptionEnum {
                sum_variant: "Endpoint",
                overlay_enum: "EndpointOverlay",
            },
            resolved_ty: quote!(crate::canonical_plan::Endpoint),
            wire_prefix: &["run", "cfg", "endpoint"],
            yaml_apply_authored: false,
            cli_overlay_authored: true,
            test_yaml_harness: "compile_yaml",
            test_yaml_indent: "    ",
            test_cli_harness: "compile_cli",
            test_document_harness: None,
        })
    } else if owner == "content_server" {
        Ok(OwnerSpec {
            path_prefix: "benchmark.content_server",
            args_struct: "CanonicalContentServerArgs",
            yaml_struct: "CanonicalContentServerYaml",
            inventory: "CONTENT_SERVER_CANONICAL_OPTIONS",
            apply_param: "content_server",
            overlay: OverlayShape::PerOptionEnum {
                sum_variant: "ContentServer",
                overlay_enum: "ContentServerOverlay",
            },
            resolved_ty: quote!(content_server::ContentServerConfig),
            wire_prefix: &["run", "cfg", "content_server"],
            yaml_apply_authored: false,
            cli_overlay_authored: false,
            test_yaml_harness: "compile_content_server_yaml",
            test_yaml_indent: "    ",
            test_cli_harness: "compile_cli",
            test_document_harness: None,
        })
    } else if owner == "metrics" {
        Ok(OwnerSpec {
            path_prefix: "benchmark.metrics",
            args_struct: "CanonicalMetricsArgs",
            yaml_struct: "CanonicalMetricsYaml",
            inventory: "METRICS_CANONICAL_OPTIONS",
            apply_param: "metrics",
            overlay: OverlayShape::PerOptionEnum {
                sum_variant: "MetricsField",
                overlay_enum: "MetricsOverlay",
            },
            resolved_ty: quote!(crate::canonical_plan::Metrics),
            wire_prefix: &["run", "cfg", "metrics"],
            yaml_apply_authored: false,
            cli_overlay_authored: false,
            test_yaml_harness: "compile_metrics_yaml",
            test_yaml_indent: "    ",
            test_cli_harness: "compile_cli",
            test_document_harness: None,
        })
    } else if owner == "mlflow" {
        Ok(OwnerSpec {
            path_prefix: "benchmark.mlflow",
            args_struct: "CanonicalMlflowArgs",
            yaml_struct: "CanonicalMlflowYaml",
            inventory: "MLFLOW_CANONICAL_OPTIONS",
            apply_param: "mlflow",
            overlay: OverlayShape::PerOptionEnum {
                sum_variant: "MlflowField",
                overlay_enum: "MlflowOverlay",
            },
            resolved_ty: quote!(crate::canonical_plan::MlflowExport),
            wire_prefix: &["run", "cfg", "export", "mlflow"],
            yaml_apply_authored: false,
            cli_overlay_authored: false,
            test_yaml_harness: "compile_mlflow_yaml",
            test_yaml_indent: "    ",
            // The mlflow CLI leaves are anchor-dependent: the export
            // builder's presence gate requires `--mlflow-tracking-uri` (a
            // hand-owned anchor), so the generated per-leaf CLI tests
            // compile through a harness that injects that anchor.
            test_cli_harness: "compile_mlflow_cli",
            test_document_harness: Some("compile_mlflow_document"),
        })
    } else if owner == "otel" {
        Ok(OwnerSpec {
            path_prefix: "benchmark.otel",
            args_struct: "CanonicalOtelArgs",
            yaml_struct: "CanonicalOtelYaml",
            inventory: "OTEL_CANONICAL_OPTIONS",
            apply_param: "otel",
            overlay: OverlayShape::PerOptionEnum {
                sum_variant: "OtelField",
                overlay_enum: "OtelOverlay",
            },
            resolved_ty: quote!(crate::canonical_plan::OtelExport),
            wire_prefix: &["run", "cfg", "export", "otel"],
            yaml_apply_authored: false,
            cli_overlay_authored: false,
            test_yaml_harness: "compile_otel_yaml",
            test_yaml_indent: "    ",
            // The otel CLI leaves are anchor-dependent: the export
            // builder's presence gate requires `--otel-url`, so the
            // generated per-leaf CLI tests compile through a harness that
            // injects that anchor.
            test_cli_harness: "compile_otel_cli",
            test_document_harness: Some("compile_otel_document"),
        })
    } else if owner == "wandb" {
        Ok(OwnerSpec {
            path_prefix: "benchmark.wandb",
            args_struct: "CanonicalWandbArgs",
            yaml_struct: "CanonicalWandbYaml",
            inventory: "WANDB_CANONICAL_OPTIONS",
            apply_param: "wandb",
            overlay: OverlayShape::PerOptionEnum {
                sum_variant: "WandbField",
                overlay_enum: "WandbOverlay",
            },
            resolved_ty: quote!(crate::canonical_plan::WandbExport),
            wire_prefix: &["run", "cfg", "export", "wandb"],
            yaml_apply_authored: false,
            cli_overlay_authored: false,
            // The wandb YAML leaves include the `online` switch, whose
            // grouped conditional policy requires a nonempty `project`: the
            // generated per-leaf YAML tests compile through the harness that
            // injects the `project: benchmarks` baseline into a non-empty
            // body that lacks it. Omission bodies stay empty, so they get
            // no baseline and still project an absent section.
            test_yaml_harness: "compile_wandb_yaml",
            test_yaml_indent: "    ",
            // The wandb CLI leaf (`--wandb-tag`) is anchor-dependent: the
            // export builder's presence gate requires `--wandb-project`, so
            // the generated per-leaf CLI tests compile through a harness that
            // injects that anchor.
            test_cli_harness: "compile_wandb_cli",
            test_document_harness: Some("compile_wandb_document"),
        })
    } else if owner == "root" {
        Ok(OwnerSpec {
            path_prefix: "",
            args_struct: "CanonicalRootArgs",
            yaml_struct: "CanonicalRootYaml",
            inventory: "ROOT_CANONICAL_OPTIONS",
            apply_param: "run",
            overlay: OverlayShape::DirectVariant { variant_prefix: "" },
            resolved_ty: quote!(crate::canonical_plan::PartialCanonicalRun),
            wire_prefix: &["run"],
            yaml_apply_authored: true,
            cli_overlay_authored: true,
            test_yaml_harness: "compile_root_yaml",
            test_yaml_indent: "",
            test_cli_harness: "compile_cli",
            test_document_harness: None,
        })
    } else if owner == "artifacts" {
        Ok(OwnerSpec {
            path_prefix: "benchmark.artifacts",
            args_struct: "CanonicalArtifactsArgs",
            yaml_struct: "CanonicalArtifactsYaml",
            inventory: "ARTIFACTS_CANONICAL_OPTIONS",
            apply_param: "artifacts",
            overlay: OverlayShape::PerOptionEnum {
                sum_variant: "ArtifactsField",
                overlay_enum: "ArtifactsOverlay",
            },
            resolved_ty: quote!(crate::canonical_plan::Artifacts),
            wire_prefix: &["run", "cfg", "artifacts"],
            yaml_apply_authored: false,
            cli_overlay_authored: false,
            test_yaml_harness: "compile_artifacts_yaml",
            test_yaml_indent: "    ",
            test_cli_harness: "compile_cli",
            test_document_harness: None,
        })
    } else if owner == "accuracy" {
        Ok(OwnerSpec {
            path_prefix: "benchmark.accuracy",
            args_struct: "CanonicalAccuracyArgs",
            yaml_struct: "CanonicalAccuracyYaml",
            inventory: "ACCURACY_CANONICAL_OPTIONS",
            apply_param: "accuracy",
            overlay: OverlayShape::PerOptionEnum {
                sum_variant: "Accuracy",
                overlay_enum: "AccuracyOverlay",
            },
            resolved_ty: quote!(crate::canonical_plan::Accuracy),
            wire_prefix: &["run", "cfg", "accuracy"],
            yaml_apply_authored: false,
            cli_overlay_authored: false,
            test_yaml_harness: "compile_accuracy_yaml",
            test_yaml_indent: "    ",
            test_cli_harness: "compile_accuracy_cli",
            test_document_harness: None,
        })
    } else if owner == "runtime" {
        Ok(OwnerSpec {
            path_prefix: "runtime",
            args_struct: "CanonicalRuntimeArgs",
            yaml_struct: "CanonicalRuntimeYaml",
            inventory: "RUNTIME_CANONICAL_OPTIONS",
            apply_param: "runtime",
            overlay: OverlayShape::PerOptionEnum {
                sum_variant: "RuntimeField",
                overlay_enum: "RuntimeOverlay",
            },
            resolved_ty: quote!(crate::canonical_plan::Runtime),
            wire_prefix: &["run", "cfg", "runtime"],
            yaml_apply_authored: false,
            cli_overlay_authored: false,
            test_yaml_harness: "compile_runtime_yaml",
            test_yaml_indent: "    ",
            test_cli_harness: "compile_cli",
            test_document_harness: None,
        })
    } else if owner == "multi_run" {
        Ok(OwnerSpec {
            path_prefix: "multi_run",
            args_struct: "CanonicalMultiRunArgs",
            yaml_struct: "CanonicalMultiRunYaml",
            inventory: "MULTI_RUN_CANONICAL_OPTIONS",
            apply_param: "multi_run",
            overlay: OverlayShape::None,
            resolved_ty: quote!(crate::canonical_plan::PartialMultiRun),
            // The multiRun policy feeds `MultiRunConfig` at profile
            // compilation, never the wire `BenchmarkRun`: the
            // generated tests assert against a synthetic document the
            // harness builds from the compiled `MultiRunConfig`.
            wire_prefix: &["multiRun"],
            yaml_apply_authored: false,
            cli_overlay_authored: false,
            test_yaml_harness: "compile_multi_run_yaml",
            test_yaml_indent: "  ",
            test_cli_harness: "compile_multi_run_cli",
            test_document_harness: None,
        })
    } else if owner == "server_metrics" {
        Ok(OwnerSpec {
            path_prefix: "benchmark.server_metrics",
            args_struct: "CanonicalServerMetricsArgs",
            yaml_struct: "CanonicalServerMetricsYaml",
            inventory: "SERVER_METRICS_CANONICAL_OPTIONS",
            apply_param: "server_metrics",
            overlay: OverlayShape::DirectVariant {
                variant_prefix: "ServerMetrics",
            },
            resolved_ty: quote!(crate::canonical_plan::ServerMetricsConfig),
            wire_prefix: &["run", "cfg", "server_metrics"],
            yaml_apply_authored: false,
            cli_overlay_authored: false,
            test_yaml_harness: "compile_server_metrics_yaml",
            test_yaml_indent: "    ",
            test_cli_harness: "compile_cli",
            test_document_harness: None,
        })
    } else if owner == "benchmark" {
        Ok(OwnerSpec {
            path_prefix: "benchmark",
            args_struct: "CanonicalBenchmarkArgs",
            yaml_struct: "CanonicalBenchmarkYaml",
            inventory: "BENCHMARK_CANONICAL_OPTIONS",
            apply_param: "config",
            // The benchmark owner assigns `RootNode<T>` resolved fields on
            // `PartialConfig`: the generated YAML apply writes the authored
            // value into the field's `config` slot, and the CLI side
            // constructs the plain-payload direct variant whose hand-written
            // apply arm assigns the `cli` slot. The variants stay unprefixed
            // (`ReplayEngine`, `UnsafeOverride`); they cannot collide with
            // the root owner's unprefixed variants because the root owner's
            // leaves name document-root fields.
            overlay: OverlayShape::RootNode { variant_prefix: "" },
            resolved_ty: quote!(crate::canonical_plan::PartialConfig),
            wire_prefix: &["run", "cfg"],
            yaml_apply_authored: false,
            cli_overlay_authored: false,
            test_yaml_harness: "compile_benchmark_yaml",
            test_yaml_indent: "  ",
            // The network-latency interlock's requires-automatic gate is
            // hand-written in `crate::profile`, so a standalone
            // `--network-latency-ping-interval` argv cannot compile: the
            // benchmark CLI harness injects the `--network-latency-automatic`
            // anchor exactly as the export owners' harnesses inject theirs.
            test_cli_harness: "compile_benchmark_cli",
            // The model/models anchor-less mutex group's YAML pin compiles a
            // raw two-key body through the two-stage capture.
            test_document_harness: Some("compile_benchmark_yaml"),
        })
    } else {
        Err(syn::Error::new(
            owner.span(),
            format!(
                "unknown canonical option owner `{owner}` (supported owners: endpoint, metrics, mlflow, otel, wandb, root, artifacts, accuracy, runtime, multi_run, server_metrics, content_server, benchmark; list and surface owners: phase, dataset, frontend, generator, kube, kube_<leaf>, config_<leaf>, metrics_<leaf>, or plugins_<leaf> leaves, and the chat, synthesize, speed_bench_report, analyze_trace, compare, validate, and controller commands)"
            ),
        ))
    }
}

/// One declaration's `OptionPath` pattern: the owner prefix plus the
/// snake_case segments of the canonical YAML key, or the field name for an
/// option with no YAML surface.
fn option_path(prefix: &str, yaml_canonical: Option<&str>, field: &str) -> String {
    let mut segments: Vec<String> = prefix
        .split('.')
        .filter(|segment| !segment.is_empty())
        .map(str::to_owned)
        .collect();
    match yaml_canonical {
        Some(canonical) => segments.extend(canonical.split('.').map(snake_case)),
        None => segments.push(field.to_owned()),
    }
    segments.join(".")
}

/// `camelCase` / `snake_case` to `snake_case`.
fn snake_case(key: &str) -> String {
    let mut snake = String::with_capacity(key.len() + 4);
    for character in key.chars() {
        if character.is_ascii_uppercase() {
            if !snake.is_empty() && !snake.ends_with('_') {
                snake.push('_');
            }
            snake.push(character.to_ascii_lowercase());
        } else {
            snake.push(character);
        }
    }
    snake
}

/// Tokens constructing the top-level typed overlay for one owner-local
/// variant carrying an authored value. `field` is the declaration field
/// ident (the struct member on the `Struct` shape); `variant` is the
/// CamelCase overlay variant ident (the enum variant on the other shapes).
/// `label` is the declaring CLI long spelling when the leaf declares
/// `label = true`: the per-option-enum construction then carries
/// `concat!("--", #long)` as the variant's second payload (the label the
/// hand-written push site attached for diagnostics). The block-level parse
/// rejects `label` on every other overlay shape, so those arms never see one.
fn overlay_construction(
    spec: &OwnerSpec,
    field: &Ident,
    variant: &Ident,
    value: proc_macro2::TokenStream,
    label: Option<&LitStr>,
) -> proc_macro2::TokenStream {
    match &spec.overlay {
        OverlayShape::PerOptionEnum {
            sum_variant,
            overlay_enum,
        } => {
            let sum_variant = format_ident!("{}", sum_variant);
            let overlay_enum = format_ident!("{}", overlay_enum);
            let construction = match label {
                Some(long) => quote!(crate::canonical_plan::#overlay_enum::#variant(
                    #value,
                    concat!("--", #long)
                )),
                None => quote!(crate::canonical_plan::#overlay_enum::#variant(#value)),
            };
            quote!(
                crate::canonical_plan::CanonicalOverlay::#sum_variant(
                    #construction,
                )
            )
        }
        OverlayShape::DirectVariant { variant_prefix }
        | OverlayShape::RootNode { variant_prefix } => {
            // The RootNode shape's CLI side is a plain direct variant: the
            // config/CLI split lives entirely in the resolved field and the
            // hand-written apply arm, which assigns the `cli` slot.
            let prefixed = format_ident!("{}{}", variant_prefix, variant);
            quote!(crate::canonical_plan::CanonicalOverlay::#prefixed(#value))
        }
        // Never emitted: an overlay-free owner has no `overlays()`.
        OverlayShape::None => {
            let _ = (field, value);
            quote!(::core::unreachable!())
        }
    }
}

/// Reviewable owner-wide exclusions from generated run-contract tests.
#[derive(Clone, Default)]
struct GeneratedTestExclusions {
    provenance: Option<LitStr>,
    sweep: Option<LitStr>,
    omission: Option<LitStr>,
    auto: Option<LitStr>,
    routing: Option<LitStr>,
}

impl Parse for GeneratedTestExclusions {
    fn parse(input: ParseStream) -> Result<Self> {
        let mut exclusions = Self::default();
        while !input.is_empty() {
            let key: Ident = input.parse()?;
            input.parse::<Token![=]>()?;
            let reason: LitStr = input.parse()?;
            if reason.value().trim().is_empty() {
                return Err(syn::Error::new(
                    reason.span(),
                    "generated test exclusion requires a non-empty reason",
                ));
            }
            let slot = match key.to_string().as_str() {
                "provenance" => &mut exclusions.provenance,
                "sweep" => &mut exclusions.sweep,
                "omission" => &mut exclusions.omission,
                "auto" => &mut exclusions.auto,
                "routing" => &mut exclusions.routing,
                _ => {
                    return Err(syn::Error::new(
                        key.span(),
                        "expected `provenance`, `sweep`, `omission`, `auto`, or `routing` exclusion",
                    ));
                }
            };
            if slot.replace(reason).is_some() {
                return Err(syn::Error::new(
                    key.span(),
                    "duplicate generated test exclusion",
                ));
            }
            if input.is_empty() {
                break;
            }
            input.parse::<Token![,]>()?;
        }
        Ok(exclusions)
    }
}

fn exclusion_tokens(reason: Option<&LitStr>) -> proc_macro2::TokenStream {
    match reason {
        Some(reason) => quote!(::std::option::Option::Some(#reason)),
        None => quote!(::std::option::Option::None),
    }
}

struct CanonicalOptionsBlock {
    owner: Ident,
    generated_tests: GeneratedTestExclusions,
    /// Opt in to registering the generated YAML fragment as a Config-v2
    /// decode type in `aiperf_workloads::resolve::options`'s `option_surface`
    /// registry. Only `aiperf` sets this: the emitted derive path resolves
    /// that lower owner through the declaring crate's own dependencies, so a
    /// consumer without `aiperf-workloads` + `linkme`
    /// fails to compile here honestly. `decode_surface = <path>;` names the
    /// registry module; bare `decode_surface;` names `crate::option_surface`.
    decode_surface: Option<syn::Path>,
    /// `options_root = <path>;`: the module that owns `canonical_plan`,
    /// `config_env` and `config_shapes`, for a declaring crate that mounts
    /// them below its root. Absent means the declaring crate's root.
    options_root: Option<syn::Path>,
    /// `generated_cases;`: emit the generated descriptor tests as
    /// harness-driven cases behind the declaring crate's case feature
    /// instead of `#[test]` functions (see the macro docs).
    generated_cases: Option<GeneratedCases>,
    /// `fallible_overlays;`: `overlays()` returns `anyhow::Result` and each
    /// `construct` constructor is fallible (a parsing-contract option's
    /// named parser).
    fallible_overlays: bool,
    /// The optional block-level `group(...);` item: the owner group's anchor
    /// policy over the block's CLI surfaces (presence gate, conditional
    /// anchor constraint, mutex pair).
    group: Option<GroupDecl>,
    /// The block-level `section(...);` items: composite YAML authoring nodes
    /// whose keyed members fold to one wire struct (the endpoint hook-policy
    /// bool-or-struct unions, the template manual section, the benchmark
    /// metadata section). Multiple sections are allowed per block.
    sections: Vec<SectionDecl>,
    options: Vec<OptionDecl>,
}

impl Parse for CanonicalOptionsBlock {
    fn parse(input: ParseStream) -> Result<Self> {
        let keyword: Ident = input.parse()?;
        if keyword != "owner" {
            return Err(syn::Error::new(
                keyword.span(),
                "expected `owner = <partial owner>;` as the first canonical_options! item",
            ));
        }
        input.parse::<Token![=]>()?;
        let owner: Ident = input.parse()?;
        let spec = owner_spec(&owner)?;
        input.parse::<Token![;]>()?;

        // Header items precede the first `#[option(...)]` (an option always
        // opens with its attributes, so a leading `Ident` here can only be a
        // header keyword). At most one each of `decode_surface;`,
        // `generated_cases;`, `generated_tests(...)`, `fallible_overlays;` and
        // `group(...)`, accepted in ANY order among themselves but all before
        // the first `section(...)`. Then any number of `section(...)` items.
        // Each arm below gates only on "not already seen" and "no group or
        // section yet", so do not read this list as an order requirement.
        let mut decode_surface = None;
        let mut options_root = None;
        let mut generated_cases = None;
        let mut generated_tests = None;
        let mut fallible_overlays = false;
        let mut group = None;
        let mut sections: Vec<SectionDecl> = Vec::new();
        while input.peek(Ident) && !input.peek2(Token![:]) {
            let keyword: Ident = input.parse()?;
            if keyword == "decode_surface"
                && decode_surface.is_none()
                && group.is_none()
                && sections.is_empty()
            {
                decode_surface = Some(parse_decode_surface(input)?);
                input.parse::<Token![;]>()?;
            } else if keyword == "options_root"
                && options_root.is_none()
                && group.is_none()
                && sections.is_empty()
            {
                input.parse::<Token![=]>()?;
                options_root = Some(input.parse::<syn::Path>()?);
                input.parse::<Token![;]>()?;
            } else if keyword == "generated_cases"
                && generated_cases.is_none()
                && group.is_none()
                && sections.is_empty()
            {
                generated_cases = Some(GeneratedCases::parse_header(input)?);
                input.parse::<Token![;]>()?;
            } else if keyword == "fallible_overlays"
                && !fallible_overlays
                && group.is_none()
                && sections.is_empty()
            {
                input.parse::<Token![;]>()?;
                fallible_overlays = true;
            } else if keyword == "group" && group.is_none() && sections.is_empty() {
                let content;
                syn::parenthesized!(content in input);
                group = Some(GroupDecl::parse(&keyword, &content)?);
                input.parse::<Token![;]>()?;
            } else if keyword == "generated_tests" && generated_tests.is_none() {
                let content;
                syn::parenthesized!(content in input);
                generated_tests = Some(content.parse::<GeneratedTestExclusions>()?);
                input.parse::<Token![;]>()?;
            } else if keyword == "section" {
                let content;
                syn::parenthesized!(content in input);
                let section = SectionDecl::parse(&keyword, &content)?;
                if let Some(existing) = sections
                    .iter()
                    .find(|declared| declared.key.value() == section.key.value())
                {
                    let mut error = syn::Error::new(
                        section.key.span(),
                        format!(
                            "duplicate section key `{}` in the block",
                            section.key.value()
                        ),
                    );
                    error.combine(syn::Error::new(
                        existing.key.span(),
                        "first section item with this key is declared here",
                    ));
                    return Err(error);
                }
                sections.push(section);
                input.parse::<Token![;]>()?;
            } else {
                return Err(syn::Error::new(
                    keyword.span(),
                    "expected `decode_surface;`, `options_root = <path>;`, `generated_cases;`, `fallible_overlays;`, `generated_tests(...)`, one `group(...);`, a `section(...);`, or the first `#[option(...)]` declaration",
                ));
            }
        }

        let mut options = Vec::new();
        while !input.is_empty() {
            options.push(input.parse::<OptionDecl>()?);
        }
        if options.is_empty() {
            return Err(syn::Error::new(
                owner.span(),
                "canonical_options! block declares no options",
            ));
        }
        reject_duplicate_spellings(&owner, &options, &sections)?;
        for section in &sections {
            section.validate(&owner, &options)?;
        }
        // A section's aliases must also stay clear of every OTHER section's
        // key and aliases (the per-section validate checks its own members
        // and the flat spellings only).
        let section_keys: std::collections::BTreeSet<String> =
            sections.iter().map(|section| section.key.value()).collect();
        for section in &sections {
            for alias in &section.aliases {
                let value = alias.value();
                if section_keys.contains(&value) {
                    return Err(syn::Error::new(
                        alias.span(),
                        format!(
                            "the section alias `{value}` shadows another section's key in the `{owner}` owner block"
                        ),
                    ));
                }
                for other in sections
                    .iter()
                    .filter(|other| !std::ptr::eq(*other, section))
                {
                    if other
                        .aliases
                        .iter()
                        .any(|other_alias| other_alias.value() == value)
                    {
                        return Err(syn::Error::new(
                            alias.span(),
                            format!(
                                "the section alias `{value}` repeats another section's alias in the `{owner}` owner block"
                            ),
                        ));
                    }
                }
            }
        }
        validate_fold_targets(&options)?;
        validate_cli_folds(&spec, &owner, &options)?;
        validate_detect_policies(&spec, &owner, &options)?;
        for option in &options {
            // A CLI label rides the label-carrying overlay variant's second
            // payload, which only a per-option-enum owner's construction
            // emits.
            if let Some(cli) = &option.cli
                && let Some(label) = &cli.label
                && !matches!(spec.overlay, OverlayShape::PerOptionEnum { .. })
            {
                return Err(syn::Error::new(
                    label.span(),
                    format!(
                        "canonical option `{}` declares cli `label = true`, but the `{owner}` owner's overlay construction carries no label payload (only a per-option-enum owner supports `label`)",
                        option.field
                    ),
                ));
            }
        }
        if let Some(group) = &group {
            group.validate(&options)?;
        }
        Ok(Self {
            owner,
            generated_tests: generated_tests.unwrap_or_default(),
            decode_surface,
            options_root,
            generated_cases,
            fallible_overlays,
            group,
            sections,
            options,
        })
    }
}

/// Block-level validation of the `fold_into` declarations: the named primary
/// must be a flat bool leaf in the same block with a `switch` CLI surface and
/// a YAML surface, carry no negation, fold at most one secondary, and not
/// itself be a fold secondary.
fn validate_fold_targets(options: &[OptionDecl]) -> Result<()> {
    let mut folded_primaries = std::collections::BTreeMap::new();
    for option in options {
        let Some((primary_ident, _fold_fn)) = &option.fold_into else {
            continue;
        };
        let primary_name = primary_ident.to_string();
        // The fold is flat-only: the primary's segments live in the flat
        // overlay/apply arms, so a nested key has no fold emission.
        let secondary_nested = option
            .yaml
            .as_ref()
            .is_some_and(|yaml| yaml.canonical.value().contains('.'));
        if secondary_nested {
            return Err(syn::Error::new(
                option.field.span(),
                format!(
                    "canonical option `{}` declares `fold_into` on a nested YAML leaf; the fold's apply segment is emitted on the flat arm only",
                    option.field
                ),
            ));
        }
        let Some(primary) = options
            .iter()
            .find(|candidate| candidate.field == *primary_ident)
        else {
            return Err(syn::Error::new(
                primary_ident.span(),
                format!(
                    "canonical option `{}` folds into unknown primary `{primary_name}` (no such field in this owner block)",
                    option.field
                ),
            ));
        };
        if !is_bool_type(&primary.ty) {
            return Err(syn::Error::new(
                primary_ident.span(),
                format!(
                    "canonical option `{}` folds into `{primary_name}`, which is not a bool declaration; the fold merges authored bools",
                    option.field
                ),
            ));
        }
        if !primary
            .cli
            .as_ref()
            .is_some_and(|cli| cli.shape == CliShape::Switch)
        {
            return Err(syn::Error::new(
                primary_ident.span(),
                format!(
                    "canonical option `{}` folds into `{primary_name}`, which lacks a `switch` CLI surface; the fold's CLI half adapts switch flags via `.then_some(true)`",
                    option.field
                ),
            ));
        }
        let primary_nested = match &primary.yaml {
            None => {
                return Err(syn::Error::new(
                    primary_ident.span(),
                    format!(
                        "canonical option `{}` folds into `{primary_name}`, which declares no YAML surface; the fold merges both surfaces' authored bools",
                        option.field
                    ),
                ));
            }
            Some(yaml) => yaml.canonical.value().contains('.'),
        };
        if primary_nested {
            return Err(syn::Error::new(
                primary_ident.span(),
                format!(
                    "canonical option `{}` folds into `{primary_name}`, a nested YAML leaf; the fold's apply segment is emitted on the flat arm only",
                    option.field
                ),
            ));
        }
        fn negation_of(decl: &OptionDecl) -> Option<&LitStr> {
            decl.cli.as_ref().and_then(|cli| cli.negation.as_ref())
        }
        if let Some(negation) = negation_of(primary).or_else(|| negation_of(option)) {
            return Err(syn::Error::new(
                negation.span(),
                "a `fold_into` pair carries no negation; a negated fold pair is the inverse direction and is not supported",
            ));
        }
        if primary.fold_into.is_some() {
            return Err(syn::Error::new(
                primary_ident.span(),
                format!(
                    "canonical option `{primary_name}` is both a fold primary and a fold secondary; fold chains are not supported"
                ),
            ));
        }
        if let Some(first_secondary) =
            folded_primaries.insert(primary_name.clone(), option.field.to_string())
        {
            return Err(syn::Error::new(
                option.field.span(),
                format!(
                    "canonical option `{primary_name}` folds two secondaries (`{first_secondary}` and `{}`); one secondary per primary",
                    option.field
                ),
            ));
        }
    }
    Ok(())
}

/// Block-level validation of the fold-constructor declarations: every
/// `cli_fold` member names an in-block primary whose CLI surface declares
/// `construct` (and which is not itself a member); no `construct` primary is
/// a `fold_into` primary or secondary (the constructor replaces the fold
/// arm's overlay segment); and `authored = false` is declared only on an
/// owner whose CLI overlay construction carries the authored-value wrap.
fn validate_cli_folds(spec: &OwnerSpec, owner: &Ident, options: &[OptionDecl]) -> Result<()> {
    for option in options {
        let Some(primary_ident) = &option.cli_fold else {
            continue;
        };
        let primary_name = primary_ident.to_string();
        let Some(primary) = options
            .iter()
            .find(|candidate| candidate.field == primary_name)
        else {
            return Err(syn::Error::new(
                primary_ident.span(),
                format!(
                    "canonical option `{}` declares `cli_fold = {primary_name}`, but the block declares no option named `{primary_name}`",
                    option.field
                ),
            ));
        };
        if primary.cli_fold.is_some() {
            return Err(syn::Error::new(
                primary_ident.span(),
                format!(
                    "canonical option `{}` declares `cli_fold = {primary_name}`, but `{primary_name}` is itself a fold-constructor member",
                    option.field
                ),
            ));
        }
        match &primary.cli {
            Some(cli) if cli.construct.is_some() => {}
            _ => {
                return Err(syn::Error::new(
                    primary_ident.span(),
                    format!(
                        "canonical option `{}` declares `cli_fold = {primary_name}`, but `{primary_name}` does not declare cli `construct`; the fold constructor's primary owns the shared overlay segment",
                        option.field
                    ),
                ));
            }
        }
    }
    for option in options {
        let Some(cli) = &option.cli else {
            continue;
        };
        if cli.construct.is_none() {
            continue;
        }
        if option.fold_into.is_some() {
            return Err(syn::Error::new(
                option.field.span(),
                format!(
                    "canonical option `{}` declares both `fold_into` and cli `construct`; the constructor replaces the fold arm's overlay segment",
                    option.field
                ),
            ));
        }
        // A `fold_into` secondary naming a construct primary would emit no
        // segment of its own while the primary's fold arm never materializes.
        if options.iter().any(|candidate| {
            candidate
                .fold_into
                .as_ref()
                .is_some_and(|(primary, _)| *primary == option.field)
        }) {
            return Err(syn::Error::new(
                option.field.span(),
                format!(
                    "canonical option `{}` declares cli `construct` while a `fold_into` secondary names it primary; the constructor replaces the fold arm's overlay segment",
                    option.field
                ),
            ));
        }
    }
    for option in options {
        let Some(cli) = &option.cli else {
            continue;
        };
        if let Some(authored) = &cli.authored
            && !spec.cli_overlay_authored
        {
            return Err(syn::Error::new(
                authored.span(),
                format!(
                    "canonical option `{}` declares cli `authored = false`, but the `{owner}` owner's CLI overlay construction carries no authored-value wrap (the opt-out exists only on an authored-overlay owner)",
                    option.field
                ),
            ));
        }
    }
    Ok(())
}

/// Fail-closed declaration checks for `auto = detect(id)` that depend on the
/// owner row; `OptionDecl::parse` covers the owner-independent combinations
/// (standard YAML apply, strict YAML validator, `enum_values`). Detection
/// maps the literal CLI token `auto` to provenance `Auto`; the mapping is
/// either generated (an authored-wrap owner's plain `String` fragment field)
/// or hand-owned (a `pack` / `construct` / fold constructor that reads the
/// raw token).
fn validate_detect_policies(spec: &OwnerSpec, owner: &Ident, options: &[OptionDecl]) -> Result<()> {
    for option in options {
        let AutoPolicy::Detect(detector) = &option.auto else {
            continue;
        };
        let Some(cli) = &option.cli else {
            continue;
        };
        let field = &option.field;
        // A switch or negated surface authors no value token (the flag's
        // valueless or bool-folding surface cannot spell `auto`).
        if cli.shape == CliShape::Switch || cli.negation.is_some() {
            return Err(syn::Error::new(
                cli.long.span(),
                format!(
                    "canonical option `{field}` declares `auto = detect(\"{}\")` on a `{}` CLI surface, which authors no value token to map to provenance `Auto`",
                    detector.value(),
                    cli.shape.name(),
                ),
            ));
        }
        // A `construct` primary's or fold-constructor member's hand-written
        // constructor owns the token mapping; nothing is generated for it.
        if cli.construct.is_some() || option.cli_fold.is_some() {
            continue;
        }
        if spec.cli_overlay_authored {
            // The generated mapping compares the fragment field against the
            // exact token, which only a plain `String` fragment field
            // supports (a `field = <type>` override or a non-`String`
            // declared type has no honest generated token grammar).
            if cli.field.is_some() || !is_string_type(&option.ty) {
                return Err(syn::Error::new(
                    cli.long.span(),
                    format!(
                        "canonical option `{field}` declares `auto = detect(\"{}\")` on the `{owner}` owner's CLI surface without `construct`; the generated token mapping requires a plain `String` fragment field",
                        detector.value(),
                    ),
                ));
            }
        } else if cli.pack.is_none() {
            // A non-authored-wrap owner generates no token mapping, so a
            // `pack` (or `construct`, above) must own it by hand.
            return Err(syn::Error::new(
                cli.long.span(),
                format!(
                    "canonical option `{field}` declares `auto = detect(\"{}\")` on the `{owner}` owner's CLI surface without `pack` or `construct`; a non-authored-wrap owner generates no token mapping, so one of them must own it",
                    detector.value(),
                ),
            ));
        }
    }
    Ok(())
}

fn reject_duplicate_spellings(
    owner: &Ident,
    options: &[OptionDecl],
    sections: &[SectionDecl],
) -> Result<()> {
    let mut cli_longs = std::collections::BTreeSet::new();
    // A section's `cli_switch` long shares the surface's clap namespace: a
    // collision with an option spelling is otherwise caught only by clap's
    // runtime debug assertion.
    for section in sections {
        if let Some(switch) = &section.cli_switch {
            let long = switch.value();
            if !cli_longs.insert(long.clone()) {
                return Err(syn::Error::new(
                    switch.span(),
                    format!("duplicate CLI long spelling `--{long}` in the `{owner}` owner block"),
                ));
            }
        }
    }
    let mut fields = std::collections::BTreeSet::new();
    let mut yaml_keys = std::collections::BTreeSet::new();
    for option in options {
        let field = option.field.to_string();
        if !fields.insert(field.clone()) {
            return Err(syn::Error::new(
                option.field.span(),
                format!("duplicate canonical option field `{field}` in the `{owner}` owner block"),
            ));
        }
        if let Some(cli) = &option.cli {
            for spelling in std::iter::once(&cli.long)
                .chain(cli.negation.iter())
                .chain(&cli.visible_aliases)
            {
                let long = spelling.value();
                if !cli_longs.insert(long.clone()) {
                    return Err(syn::Error::new(
                        spelling.span(),
                        format!(
                            "duplicate CLI long spelling `--{long}` in the `{owner}` owner block"
                        ),
                    ));
                }
            }
        }
        if let Some(yaml) = &option.yaml {
            // A nested member's aliases decode inside the generated section
            // struct (the canonical key's section prefix scopes them), so an
            // alias is recorded under the same dotted path as a canonical key
            // of that section: it collides with a sibling's canonical key or
            // alias, never with a same-named key of another section.
            let canonical = yaml.canonical.value();
            if !yaml_keys.insert(canonical.clone()) {
                return Err(syn::Error::new(
                    yaml.canonical.span(),
                    format!("duplicate YAML key `{canonical}` in the `{owner}` owner block"),
                ));
            }
            let scope = canonical
                .rsplit_once('.')
                .map(|(prefix, _)| prefix.to_owned());
            for key in &yaml.aliases {
                let value = key.value();
                let scoped = match &scope {
                    Some(prefix) => format!("{prefix}.{value}"),
                    None => value.clone(),
                };
                if !yaml_keys.insert(scoped) {
                    return Err(syn::Error::new(
                        key.span(),
                        format!("duplicate YAML key `{value}` in the `{owner}` owner block"),
                    ));
                }
            }
        }
    }
    Ok(())
}

/// The block-level `group(...)` declaration: one owner group's anchor policy
/// over the block's CLI surfaces. Three policy arms compose, enforced in
/// declaration order presence -> conditional -> mutex by the generated
/// `enforce_group_policies`:
///
/// - `presence = "<cli message>"` rejects any CLI-authored group member when
///   the anchor is not CLI-authored; the two-literal form
///   `presence = ("<cli message>", "<yaml message>")` additionally pins the
///   YAML-side message the hand-written section consumption keeps.
/// - `conditional_nonempty = (<condition>, "<cli message>", "<yaml message>")`
///   rejects the named `switch` condition when the anchor's CLI-authored
///   value is absent or trim-empty.
/// - `mutex = (<first>, <second>, "<cli message>", "<yaml message>")` rejects
///   the co-authored pair.
///
/// The anchor is a declared option. When it carries an in-block CLI surface
/// the generated `enforce_group_policies()` takes no argument; when the
/// anchor is hand-owned (declared without a CLI surface) it takes
/// `anchor_authored: bool`, which the caller computes from the hand field.
struct GroupDecl {
    /// The anchor field the presence/conditional policies are defined
    /// relative to. Optional: a group may declare `mutex` alone (the
    /// benchmark `model`/`models` pair has no anchor), in which case the
    /// emission skips `any_cli_authored()` and `enforce_group_policies()`
    /// takes no anchor parameter. `presence`/`conditional_nonempty` without
    /// an anchor are compile errors.
    anchor: Option<Ident>,
    /// Span of the `group` keyword: the error anchor for declarations whose
    /// failures predate (or lack) the anchor field.
    decl_span: proc_macro2::Span,
    presence: Option<(LitStr, Option<LitStr>)>,
    conditional_nonempty: Option<(Ident, LitStr, LitStr)>,
    mutex: Option<(Ident, Ident, LitStr, LitStr)>,
}

impl GroupDecl {
    fn parse(keyword: &Ident, input: ParseStream) -> Result<Self> {
        let mut anchor = None;
        let mut presence = None;
        let mut conditional_nonempty = None;
        let mut mutex = None;
        while !input.is_empty() {
            let key: Ident = input.parse()?;
            input.parse::<Token![=]>()?;
            if key == "anchor" {
                if anchor.is_some() {
                    return Err(syn::Error::new(
                        key.span(),
                        "duplicate `anchor` key in the `group(...)` declaration",
                    ));
                }
                anchor = Some(input.parse::<Ident>()?);
            } else if key == "presence" {
                if presence.is_some() {
                    return Err(syn::Error::new(
                        key.span(),
                        "duplicate `presence` key in the `group(...)` declaration",
                    ));
                }
                presence = Some(if input.peek(syn::token::Paren) {
                    let pair;
                    syn::parenthesized!(pair in input);
                    let cli: LitStr = pair.parse()?;
                    pair.parse::<Token![,]>()?;
                    let yaml: LitStr = pair.parse()?;
                    let _trailing: Option<Token![,]> = pair.parse()?;
                    if !pair.is_empty() {
                        return Err(pair.error(
                            "`presence = (\"<cli>\", \"<yaml>\")` takes exactly two literals",
                        ));
                    }
                    (cli, Some(yaml))
                } else {
                    (input.parse::<LitStr>()?, None)
                });
            } else if key == "conditional_nonempty" {
                if conditional_nonempty.is_some() {
                    return Err(syn::Error::new(
                        key.span(),
                        "duplicate `conditional_nonempty` key in the `group(...)` declaration",
                    ));
                }
                let inner;
                syn::parenthesized!(inner in input);
                let condition: Ident = inner.parse()?;
                inner.parse::<Token![,]>()?;
                let cli: LitStr = inner.parse()?;
                inner.parse::<Token![,]>()?;
                let yaml: LitStr = inner.parse()?;
                let _trailing: Option<Token![,]> = inner.parse()?;
                if !inner.is_empty() {
                    return Err(inner.error(
                        "`conditional_nonempty = (<condition>, \"<cli>\", \"<yaml>\")` takes a field and two literals",
                    ));
                }
                conditional_nonempty = Some((condition, cli, yaml));
            } else if key == "mutex" {
                if mutex.is_some() {
                    return Err(syn::Error::new(
                        key.span(),
                        "duplicate `mutex` key in the `group(...)` declaration",
                    ));
                }
                let inner;
                syn::parenthesized!(inner in input);
                let first: Ident = inner.parse()?;
                inner.parse::<Token![,]>()?;
                let second: Ident = inner.parse()?;
                inner.parse::<Token![,]>()?;
                let cli: LitStr = inner.parse()?;
                inner.parse::<Token![,]>()?;
                let yaml: LitStr = inner.parse()?;
                let _trailing: Option<Token![,]> = inner.parse()?;
                if !inner.is_empty() {
                    return Err(inner.error(
                        "`mutex = (<first>, <second>, \"<cli>\", \"<yaml>\")` takes two fields and two literals",
                    ));
                }
                if first == second {
                    return Err(syn::Error::new(
                        second.span(),
                        "`mutex` requires two distinct fields",
                    ));
                }
                mutex = Some((first, second, cli, yaml));
            } else {
                return Err(syn::Error::new(
                    key.span(),
                    format!(
                        "unknown `group(...)` key `{key}` (supported keys: anchor, presence, conditional_nonempty, mutex)"
                    ),
                ));
            }
            if input.is_empty() {
                break;
            }
            input.parse::<Token![,]>()?;
        }
        // The anchor is optional only for a mutex-only group: `presence` and
        // `conditional_nonempty` are both defined relative to the anchor, so
        // declaring either without one has no meaning to enforce.
        if anchor.is_none() {
            if let Some((message, _)) = &presence {
                return Err(syn::Error::new(
                    message.span(),
                    "the `presence` policy is defined relative to the group anchor; declare `anchor = <field>`",
                ));
            }
            if let Some((condition, _, _)) = &conditional_nonempty {
                return Err(syn::Error::new(
                    condition.span(),
                    "the `conditional_nonempty` policy is defined relative to the group anchor; declare `anchor = <field>`",
                ));
            }
        }
        if presence.is_none() && conditional_nonempty.is_none() && mutex.is_none() {
            return Err(syn::Error::new(
                keyword.span(),
                "the `group(...)` declaration declares no policy (supported keys: presence, conditional_nonempty, mutex)",
            ));
        }
        Ok(Self {
            anchor,
            decl_span: keyword.span(),
            presence,
            conditional_nonempty,
            mutex,
        })
    }

    /// The span errors anchor on: the anchor field's ident when the group
    /// declares one, the `group` keyword otherwise.
    fn anchor_span(&self) -> proc_macro2::Span {
        self.anchor
            .as_ref()
            .map(Ident::span)
            .unwrap_or(self.decl_span)
    }

    /// Cross-field validation once the block's options are parsed. Every
    /// named field must be a declared option; the policy arms constrain the
    /// shapes they read so the generated checks stay honest.
    fn validate(&self, options: &[OptionDecl]) -> Result<()> {
        let declared = |field: &Ident| options.iter().find(|option| option.field == *field);
        let anchor_decl = self
            .anchor
            .as_ref()
            .map(|anchor| {
                declared(anchor).ok_or_else(|| {
                    syn::Error::new(
                        anchor.span(),
                        format!(
                            "the `group(...)` anchor `{anchor}` names no declared option in this block"
                        ),
                    )
                })
            })
            .transpose()?;
        // The generated policy tests live in a sibling `mod group_policy`; a
        // field of that name would collide with the module.
        if let Some(option) = options.iter().find(|option| option.field == "group_policy") {
            return Err(syn::Error::new(
                option.field.span(),
                "the field name `group_policy` collides with the generated group-policy test module",
            ));
        }
        // The group governs the block's CLI surfaces; with none at all the
        // policy is unreachable from argv.
        if !options.iter().any(|option| option.cli.is_some()) {
            return Err(syn::Error::new(
                self.anchor_span(),
                "the `group(...)` declaration requires at least one option with an in-block CLI surface",
            ));
        }
        // The generated `any_cli_authored` check is one expression over every
        // CLI-surfaced member; a `#[cfg(...)]` member cannot be gated inside
        // an expression, so group members must be cfg-free.
        if let Some(option) = options
            .iter()
            .find(|option| option.cli.is_some() && !option.cfgs.is_empty())
        {
            return Err(syn::Error::new(
                option.field.span(),
                "a `group(...)` block's CLI-surfaced members must not carry `#[cfg(...)]` (the generated `any_cli_authored` expression cannot gate individual members)",
            ));
        }
        if let Some((condition, _, _)) = &self.conditional_nonempty {
            // Parse time guarantees the anchor for a conditional group.
            let anchor_decl =
                anchor_decl.expect("a conditional group declares an anchor (parse-time gate)");
            let condition_decl = declared(condition).ok_or_else(|| {
                syn::Error::new(
                    condition.span(),
                    format!(
                        "the `conditional_nonempty` condition `{condition}` names no declared option in this block"
                    ),
                )
            })?;
            let condition_cli = condition_decl.cli.as_ref().ok_or_else(|| {
                syn::Error::new(
                    condition.span(),
                    format!(
                        "the `conditional_nonempty` condition `{condition}` must carry an in-block CLI surface"
                    ),
                )
            })?;
            if condition_cli.shape != CliShape::Switch {
                return Err(syn::Error::new(
                    condition.span(),
                    format!(
                        "the `conditional_nonempty` condition `{condition}` must be a `switch` CLI surface"
                    ),
                ));
            }
            // The generated check triggers on the affirm flag; a negated
            // condition would make "the condition is set" ambiguous.
            if condition_cli.negation.is_some() {
                return Err(syn::Error::new(
                    condition.span(),
                    format!(
                        "the `conditional_nonempty` condition `{condition}` must not declare a `negation`"
                    ),
                ));
            }
            // The generated check reads the anchor's authored value, so the
            // anchor must carry an in-block CLI surface and be string-typed.
            if anchor_decl.cli.is_none() {
                return Err(syn::Error::new(
                    self.anchor_span(),
                    "`conditional_nonempty` requires the anchor to carry an in-block CLI surface (the generated check reads the authored value)",
                ));
            }
            if !is_string_typed(&anchor_decl.ty) {
                return Err(syn::Error::new(
                    self.anchor_span(),
                    "`conditional_nonempty` requires a `String` or `Option<String>` anchor",
                ));
            }
        }
        if let Some((first, second, _, _)) = &self.mutex {
            for member in [first, second] {
                let member_decl = declared(member).ok_or_else(|| {
                    syn::Error::new(
                        member.span(),
                        format!(
                            "the `mutex` member `{member}` names no declared option in this block"
                        ),
                    )
                })?;
                if member_decl.cli.is_none() {
                    return Err(syn::Error::new(
                        member.span(),
                        format!("the `mutex` member `{member}` must carry an in-block CLI surface"),
                    ));
                }
                // Co-authorship of a negated surface would count its `no-…`
                // flag as authoring the member; keep the pair unambiguous.
                if member_decl
                    .cli
                    .as_ref()
                    .is_some_and(|cli| cli.negation.is_some())
                {
                    return Err(syn::Error::new(
                        member.span(),
                        format!("the `mutex` member `{member}` must not declare a `negation`"),
                    ));
                }
            }
        }
        Ok(())
    }
}

/// The block-level `section(...)` declaration: one composite YAML authoring
/// node whose keyed members (ordinary per-option declarations sharing the
/// section's dotted `yaml(canonical = "<section>.<member>")` prefix) fold to
/// one wire struct. The item attaches what the flat one-section-deep
/// subsection shape cannot express:
///
/// - `key = "<section>"` names the canonical section spelling and
///   `aliases = [...]` its accepted alternates; the flat subsection shape
///   derives the section key from the members and emits no section aliases.
/// - `union = bool_or` wraps the generated section struct in `ConfigBoolOr`
///   and emits the per-variant apply arms:
///   absent stores nothing, `Flag(false)` stores `None`, `Flag(true)`
///   materializes the section default, `Config` materializes and runs the
///   member applies. Every member of a union section declares
///   `absence = grouped(<fn>)` naming the same function.
/// - `cli_switch = "<flag>"` with `cli_switch_help = "<text>"` declares the
///   section's CLI switch (rejected without `union = bool_or`): a valueless
///   `bool` field emitted immediately before the section's first CLI-surfaced
///   member, with the section's CLI overlay construction any-presence over
///   the switch and member flags, authoring the `wire = <struct path>` struct
///   as a struct literal. `cli_switch_heading = "<group>"` adds the switch
///   flag's clap `help_heading`.
/// - `apply = manual` emits decode, the closed key set, descriptors, and
///   tests but no apply: hand consumption reads the section struct at its
///   consumption point. Rejected with `union`, `cli_switch`, or `wire`.
struct SectionDecl {
    /// Span of the `section` keyword: the error anchor for item-level
    /// failures (unknown keys, mode combinations).
    decl_span: proc_macro2::Span,
    /// The canonical section key (`key = "resetKvCache"`).
    key: LitStr,
    /// Accepted input-only section spellings (`aliases = ["reset_kv_cache"]`).
    aliases: Vec<LitStr>,
    /// `union = bool_or`: the only union mode, kept as the declaring ident
    /// for span-accurate rejection of unknown modes.
    union: Option<Ident>,
    /// `cli_switch = "<flag>"`: the section's CLI switch spelling.
    cli_switch: Option<LitStr>,
    /// `cli_switch_help = "<text>"`: the switch flag's help text.
    cli_switch_help: Option<LitStr>,
    /// `cli_switch_heading = "<group>"`: the switch flag's clap
    /// `help_heading` (optional; the section's group when declared).
    cli_switch_heading: Option<LitStr>,
    /// `wire = <struct path>`: the wire struct the section's CLI overlay
    /// construction authors as a struct literal (required exactly when the
    /// section carries CLI surfaces).
    wire: Option<ExprPath>,
    /// `apply = manual`: hand consumption reads the section struct; the
    /// generated code emits no apply.
    apply_manual: Option<Ident>,
}

impl SectionDecl {
    fn parse(keyword: &Ident, input: ParseStream) -> Result<Self> {
        let mut key = None;
        let mut aliases = None;
        let mut union = None;
        let mut cli_switch = None;
        let mut cli_switch_help = None;
        let mut cli_switch_heading = None;
        let mut wire = None;
        let mut apply_manual = None;
        while !input.is_empty() {
            let item_key: Ident = input.parse()?;
            input.parse::<Token![=]>()?;
            if item_key == "key" {
                if key.is_some() {
                    return Err(syn::Error::new(
                        item_key.span(),
                        "duplicate `key` in the `section(...)` declaration",
                    ));
                }
                key = Some(input.parse::<LitStr>()?);
            } else if item_key == "aliases" {
                if aliases.is_some() {
                    return Err(syn::Error::new(
                        item_key.span(),
                        "duplicate `aliases` in the `section(...)` declaration",
                    ));
                }
                let content;
                bracketed!(content in input);
                let entries = content
                    .parse_terminated(|item: ParseStream| item.parse::<LitStr>(), Token![,])?
                    .into_iter()
                    .collect::<Vec<_>>();
                let mut seen_aliases = std::collections::BTreeSet::new();
                for entry in &entries {
                    if entry.value().is_empty() {
                        return Err(syn::Error::new(
                            entry.span(),
                            "empty `aliases` entry in the `section(...)` declaration",
                        ));
                    }
                    if !seen_aliases.insert(entry.value()) {
                        return Err(syn::Error::new(
                            entry.span(),
                            format!(
                                "repeated `aliases` entry `{}` in the `section(...)` declaration",
                                entry.value()
                            ),
                        ));
                    }
                }
                aliases = Some(entries);
            } else if item_key == "union" {
                if union.is_some() {
                    return Err(syn::Error::new(
                        item_key.span(),
                        "duplicate `union` in the `section(...)` declaration",
                    ));
                }
                let mode: Ident = input.parse()?;
                if mode != "bool_or" {
                    return Err(syn::Error::new(
                        mode.span(),
                        "unknown `section(...)` union mode (expected `bool_or`; no other union mode is supported)",
                    ));
                }
                union = Some(mode);
            } else if item_key == "cli_switch" {
                if cli_switch.is_some() {
                    return Err(syn::Error::new(
                        item_key.span(),
                        "duplicate `cli_switch` in the `section(...)` declaration",
                    ));
                }
                let spelling: LitStr = input.parse()?;
                if spelling.value().starts_with("--") {
                    return Err(syn::Error::new(
                        spelling.span(),
                        "section `cli_switch` spelling must not include the leading `--`",
                    ));
                }
                cli_switch = Some(spelling);
            } else if item_key == "cli_switch_help" {
                if cli_switch_help.is_some() {
                    return Err(syn::Error::new(
                        item_key.span(),
                        "duplicate `cli_switch_help` in the `section(...)` declaration",
                    ));
                }
                let help = input.parse::<LitStr>()?;
                if help.value().trim().is_empty() {
                    return Err(syn::Error::new(
                        help.span(),
                        "`cli_switch_help` must not be empty; the generated switch flag needs user-facing help text",
                    ));
                }
                cli_switch_help = Some(help);
            } else if item_key == "cli_switch_heading" {
                if cli_switch_heading.is_some() {
                    return Err(syn::Error::new(
                        item_key.span(),
                        "duplicate `cli_switch_heading` in the `section(...)` declaration",
                    ));
                }
                let heading = input.parse::<LitStr>()?;
                if heading.value().trim().is_empty() {
                    return Err(syn::Error::new(
                        heading.span(),
                        "`cli_switch_heading` must not be empty",
                    ));
                }
                cli_switch_heading = Some(heading);
            } else if item_key == "wire" {
                if wire.is_some() {
                    return Err(syn::Error::new(
                        item_key.span(),
                        "duplicate `wire` in the `section(...)` declaration",
                    ));
                }
                wire = Some(input.parse::<ExprPath>()?);
            } else if item_key == "apply" {
                if apply_manual.is_some() {
                    return Err(syn::Error::new(
                        item_key.span(),
                        "duplicate `apply` in the `section(...)` declaration",
                    ));
                }
                let mode: Ident = input.parse()?;
                if mode != "manual" {
                    return Err(syn::Error::new(
                        mode.span(),
                        "unknown `section(...)` apply mode (expected `manual`; the generated apply is the default)",
                    ));
                }
                apply_manual = Some(mode);
            } else {
                return Err(syn::Error::new(
                    item_key.span(),
                    format!(
                        "unknown `section(...)` key `{item_key}` (supported keys: key, aliases, union, cli_switch, cli_switch_help, cli_switch_heading, wire, apply)"
                    ),
                ));
            }
            if input.is_empty() {
                break;
            }
            input.parse::<Token![,]>()?;
        }
        let key = key.ok_or_else(|| {
            syn::Error::new(
                keyword.span(),
                "the `section(...)` declaration requires `key = \"<section>\"`",
            )
        })?;
        // The switch is defined as the CLI spelling of the union's flag
        // variant, so it requires the union; its help text must ride with it
        // (a help text without a switch has nothing to annotate).
        if let (Some(switch), None) = (&cli_switch, &union) {
            return Err(syn::Error::new(
                switch.span(),
                "a `section(...)` declaring `cli_switch` must declare `union = bool_or`; the switch is the CLI spelling of the union's flag variant",
            ));
        }
        if let (Some(help), None) = (&cli_switch_help, &cli_switch) {
            return Err(syn::Error::new(
                help.span(),
                "a `section(...)` declaring `cli_switch_help` must declare `cli_switch`",
            ));
        }
        if let (Some(switch), None) = (&cli_switch, &cli_switch_help) {
            return Err(syn::Error::new(
                switch.span(),
                "a `section(...)` declaring `cli_switch` requires `cli_switch_help = \"<text>\"`",
            ));
        }
        if let (Some(heading), None) = (&cli_switch_heading, &cli_switch) {
            return Err(syn::Error::new(
                heading.span(),
                "a `section(...)` declaring `cli_switch_heading` must declare `cli_switch`",
            ));
        }
        // A manual apply reads the section struct at its consumption point;
        // the union apply arms, the CLI switch, and the wire struct all exist
        // to serve the generated apply/overlay halves, none of which a manual
        // section emits.
        if apply_manual.is_some() {
            for (key, present) in [
                ("union", union.is_some()),
                ("cli_switch", cli_switch.is_some()),
                ("wire", wire.is_some()),
            ] {
                if present {
                    return Err(syn::Error::new(
                        keyword.span(),
                        format!(
                            "a `section(...)` declaring `apply = manual` must not declare `{key}`; hand consumption owns the store the generated `{key}` machinery serves"
                        ),
                    ));
                }
            }
        }
        let aliases = with_case_counterpart(&key, aliases.unwrap_or_default());
        Ok(Self {
            decl_span: keyword.span(),
            key,
            aliases,
            union,
            cli_switch,
            cli_switch_help,
            cli_switch_heading,
            wire,
            apply_manual,
        })
    }

    /// Cross-field validation once the block's options are parsed: match the
    /// section's members by dotted-key prefix and enforce the per-mode member
    /// shapes.
    fn validate(&self, owner: &Ident, options: &[OptionDecl]) -> Result<()> {
        let spec = owner_spec(owner)?;
        let prefix = format!("{}.", self.key.value());
        let members: Vec<&OptionDecl> = options
            .iter()
            .filter(|option| {
                option
                    .yaml
                    .as_ref()
                    .is_some_and(|yaml| yaml.canonical.value().starts_with(&prefix))
            })
            .collect();
        if members.is_empty() {
            return Err(syn::Error::new(
                self.key.span(),
                format!(
                    "the section key `{}` matches no option's dotted `yaml(canonical = ...)` prefix in this block",
                    self.key.value()
                ),
            ));
        }
        if self.apply_manual.is_some() {
            for member in &members {
                if let Some(transform) = &member.transform {
                    return Err(syn::Error::new(
                        transform.path.span(),
                        format!(
                            "a member of the `apply = manual` section `{}` declares `transform`; the hand-written YAML apply would store the untransformed value",
                            self.key.value()
                        ),
                    ));
                }
            }
        }
        // The alias spellings must never shadow another declaration's keys,
        // another section's key, or a flat key/alias in the same block (the
        // block parse checks section keys against one another).
        let mut flat_spellings = std::collections::BTreeSet::new();
        for option in options {
            if let Some(yaml) = &option.yaml {
                let value = yaml.canonical.value();
                if !value.starts_with(&prefix) {
                    flat_spellings.insert(value);
                }
                for alias in &yaml.aliases {
                    flat_spellings.insert(alias.value());
                }
            }
        }
        let section_key = self.key.value();
        if flat_spellings.contains(&section_key) {
            return Err(syn::Error::new(
                self.key.span(),
                format!(
                    "the section key `{section_key}` shadows a flat canonical key or alias in the same owner block"
                ),
            ));
        }
        for alias in &self.aliases {
            let value = alias.value();
            if flat_spellings.contains(&value) {
                return Err(syn::Error::new(
                    alias.span(),
                    format!(
                        "the section alias `{value}` shadows a flat canonical key or alias in the same owner block"
                    ),
                ));
            }
            if value == section_key {
                return Err(syn::Error::new(
                    alias.span(),
                    format!("the section alias `{value}` repeats the section key"),
                ));
            }
        }
        let carries_cli =
            self.cli_switch.is_some() || members.iter().any(|member| member.cli.is_some());
        // A union section wraps the generated section struct in
        // `ConfigBoolOr` and applies onto an `Option<struct>` resolved field;
        // a RootNode-shape owner's resolved field is a config/CLI
        // replacement-root pair, which has no honest union emission.
        if self.union.is_some() && matches!(&spec.overlay, OverlayShape::RootNode { .. }) {
            return Err(syn::Error::new(
                self.key.span(),
                format!(
                    "the section key `{section_key}` declares `union = bool_or` on a RootNode-shape owner; the union applies onto an `Option` resolved section, which a RootNode config/CLI replacement-root pair is not"
                ),
            ));
        }
        // The wire struct is the CLI overlay construction's payload: required
        // exactly when the section carries CLI surfaces (the switch or a
        // member flag authors the struct literal), rejected otherwise.
        match (&self.wire, carries_cli) {
            (None, true) => {
                return Err(syn::Error::new(
                    self.key.span(),
                    format!(
                        "the section key `{section_key}` carries CLI surfaces and requires `wire = <struct path>` naming the struct the generated overlay construction authors"
                    ),
                ));
            }
            (Some(wire), false) => {
                return Err(syn::Error::new(
                    wire.path
                        .segments
                        .last()
                        .map_or(self.decl_span, |segment| segment.ident.span()),
                    format!(
                        "the section key `{section_key}` declares `wire = ...` but carries no CLI surface; the wire struct names the CLI overlay construction's payload"
                    ),
                ));
            }
            _ => {}
        }
        for member in &members {
            match (&member.absence, self.union.is_some()) {
                (AbsencePolicy::Required, true) => {
                    return Err(syn::Error::new(
                        member.field.span(),
                        format!(
                            "canonical option `{}` declares `absence = required` inside a union section; a union section's members are unanimously `absence = grouped(<fn>)`",
                            member.field
                        ),
                    ));
                }
                (AbsencePolicy::Default(_), true) => {
                    return Err(syn::Error::new(
                        member.field.span(),
                        format!(
                            "canonical option `{}` declares `absence = default(...)` inside a union section; a union section's members are unanimously `absence = grouped(<fn>)` (the union materializes the section default as a whole)",
                            member.field
                        ),
                    ));
                }
                (AbsencePolicy::Required, false) if self.apply_manual.is_none() => {
                    return Err(syn::Error::new(
                        member.field.span(),
                        format!(
                            "canonical option `{}` declares `absence = required` outside an `apply = manual` section; serde's own missing-field rejection is expressible only where hand consumption reads the section struct",
                            member.field
                        ),
                    ));
                }
                _ => {}
            }
        }
        if self.union.is_some() {
            // Unanimity: every member names the same grouped policy function
            // (the section's wire-struct default owner, as a descriptor
            // record; materialization itself stays `Default::default()`).
            let mut grouped_fn: Option<String> = None;
            for member in &members {
                let AbsencePolicy::Grouped(policy) = &member.absence else {
                    return Err(syn::Error::new(
                        member.field.span(),
                        format!(
                            "canonical option `{}` is a member of a `union = bool_or` section and must declare `absence = grouped(<fn>)` naming the section's wire-struct default owner",
                            member.field
                        ),
                    ));
                };
                let name = path_literal(policy).value();
                match &grouped_fn {
                    None => grouped_fn = Some(name),
                    Some(existing) if *existing == name => {}
                    Some(existing) => {
                        return Err(syn::Error::new(
                            member.field.span(),
                            format!(
                                "canonical option `{}` declares `absence = grouped({name})` but the union section's other members declare `grouped({existing})`; the grouped function must be unanimous per section",
                                member.field
                            ),
                        ));
                    }
                }
            }
        } else {
            // CLI surfaces on members belong to union sections alone: the
            // group fold they feed is defined as the union flag variant's CLI
            // spelling.
            if let Some(member) = members.iter().find(|member| member.cli.is_some()) {
                return Err(syn::Error::new(
                    member.field.span(),
                    format!(
                        "canonical option `{}` declares a CLI surface as a member of a non-union section; member CLI surfaces are supported only in `union = bool_or` sections",
                        member.field
                    ),
                ));
            }
        }
        Ok(())
    }
}

struct CliSurface {
    long: LitStr,
    help: LitStr,
    /// `heading = "<group>"`: the clap `help_heading` grouping this flag is
    /// listed under in `--help` output.
    heading: Option<LitStr>,
    validate: Option<ExprPath>,
    shape: CliShape,
    visible_aliases: Vec<LitStr>,
    allow_hyphen_values: Option<LitBool>,
    /// `value_parser = <expr>`: the clap value converter emitted verbatim.
    value_parser: Option<syn::Expr>,
    /// `num_args = 1..` (emitted verbatim) for vector surfaces whose
    /// hand-written clap arm accepted multiple space-separated values.
    num_args: Option<syn::Expr>,
    /// `value_delimiter = ','` (one character) for vector surfaces whose
    /// hand-written clap arm split one value on a delimiter.
    value_delimiter: Option<LitChar>,
    /// `negation = "no-<flag>"` on a `switch`/`optional_value` shape: a
    /// second valueless `bool` field in mutual conflict with the affirm
    /// field, projecting `false` when set.
    negation: Option<LitStr>,
    /// Help for the negation flag; defaults to ``Disable `--<flag>` ``.
    negation_help: Option<LitStr>,
    /// `label = true` on a `value` shape of a per-option-enum owner: the CLI
    /// overlay construction carries `concat!("--", #long)` as the variant's
    /// second payload, reproducing the label the hand-written push site
    /// attached for diagnostics.
    label: Option<LitBool>,
    /// `short = 'm'`: the clap short spelling, emitted verbatim on the affirm
    /// field's `#[arg(..)]` attribute.
    short: Option<LitChar>,
    /// `variant = <name>`: overrides the derived CamelCase owner-local overlay
    /// variant name for the CLI overlay construction (two declarations whose
    /// surfaces pack into one shared variant, e.g. the benchmark
    /// `model`/`models` pair both authoring `ModelItems`).
    variant: Option<Ident>,
    /// `pack = fn`: a `fn(<cli field type>) -> <payload type>` applied to the
    /// authored value at overlay construction, replacing the plain clone (the
    /// benchmark pair's `Vec<ModelItem>`-producing packs).
    pack: Option<ExprPath>,
    /// `field = <type>`: overrides the CLI fragment field type (emitted
    /// verbatim) when the CLI surface authors a different shape than the
    /// declared YAML type — `model_names` declares `ConfigModels` for YAML
    /// while its CLI surface collects `Vec<String>`.
    field: Option<Type>,
    /// `construct = fn` on a fold-constructor primary: replaces the generated
    /// CLI overlay segment with `overlays.extend(fn(self))`, gated on
    /// any-presence of the primary plus its `cli_fold` members. The
    /// hand-written constructor (`fn(&<owner args fragment>) ->
    /// Vec<CanonicalOverlay>`) names any overlay variant, including another
    /// owner's (the cross-owner extension of the same-owner fold arm).
    construct: Option<ExprPath>,
    /// `authored = false` on a CLI surface of an owner whose
    /// `cli_overlay_authored` is set: this option's overlay construction
    /// emits the bare payload without the `AuthoredValue::Explicit` wrap; the
    /// apply arm owns the provenance wrap itself.
    authored: Option<LitBool>,
}

/// How a CLI surface takes its authored value. `Value` (the default) requires
/// one (`--flag <value>`); `OptionalValue` makes the value optional, a bare
/// flag authoring `true` (`num_args = 0..=1, default_missing_value = "true"`);
/// `Switch` takes no value at all, the flag's presence authoring `true`. The
/// last two reproduce the two existing boolean CLI surfaces exactly and are
/// restricted to `bool` options, except that `Switch` also accepts an
/// `Option<bool>` declaration: the valueless fragment field stays a plain
/// `bool`, and the declaration's `Option` expresses only the resolved
/// field's nullability (YAML `null` authors omission).
#[derive(Clone, Copy, PartialEq, Eq)]
enum CliShape {
    Value,
    OptionalValue,
    Switch,
}

impl CliShape {
    fn name(self) -> &'static str {
        match self {
            CliShape::Value => "value",
            CliShape::OptionalValue => "optional_value",
            CliShape::Switch => "switch",
        }
    }
}

struct YamlSurface {
    canonical: LitStr,
    aliases: Vec<LitStr>,
    /// `deserialize_with = fn` names a `fn<'de, D>(D) -> Result<Option<#ty>,
    /// D::Error>` emitted as `deserialize_with = "fn_path"` on the fragment
    /// field; the accuracy owner uses it to reproduce the hand-written
    /// one-or-many scalar-or-list decode with per-entry CSV split and trim.
    deserialize_with: Option<ExprPath>,
    /// `omission_body = "..."` overrides the empty body the generated
    /// omission test compiles. A leaf in an absentable section whose
    /// resolved field is a plain (non-`Option`) value — the mlflow owner's
    /// `artifactGlobs: Vec<String>` — materializes its default only when the
    /// section is present: an omitted section authors no sink, so the wire
    /// projects absence (null), not the default. The override supplies the
    /// section's required baseline (the mlflow `trackingUri`) so the sink
    /// exists and omission of the leaf itself resolves the default.
    omission_body: Option<LitStr>,
    /// `apply = manual`: the leaf's YAML apply is hand-written (an operation
    /// leaf's derived multi-field mutation, or a cross-section fold consumed
    /// by merge machinery), so the generated apply emits the authored value's
    /// validate call only and the hand consumption reads the fragment field.
    apply_manual: Option<Ident>,
}

#[derive(Default)]
struct Samples {
    cli_valid: Vec<LitStr>,
    /// Extra CLI arguments every `cli_valid` sample is authored beside.
    ///
    /// An option whose value cannot stand alone — a bind host that needs a
    /// port to be effective — is legitimately refused when authored by itself,
    /// so its generated CLI sample tests author the companion too rather than
    /// losing the surface's coverage. `yaml_companion` is the YAML
    /// counterpart; an option that cannot stand alone declares both.
    cli_companion: Vec<LitStr>,
    cli_invalid: Vec<LitStr>,
    yaml_valid: Vec<LitStr>,
    /// Extra YAML `(key, sample)` lines every `yaml_valid` sample is authored
    /// beside, the YAML counterpart of `cli_companion`.
    ///
    /// The pairs join the section's required-sibling lines, so a YAML body
    /// whose leaf cannot stand alone (a bind host with no effective port)
    /// still authors an invocation the resolved runtime accepts.
    yaml_companion: Vec<(LitStr, LitStr)>,
    yaml_invalid: Vec<LitStr>,
}

enum AbsencePolicy {
    Required,
    Default(ExprPath),
    Grouped(ExprPath),
}

enum AutoPolicy {
    Forbidden,
    Detect(LitStr),
    Literal,
}

struct OptionDecl {
    docs: Vec<Attribute>,
    cfgs: Vec<Attribute>,
    field: Ident,
    ty: Type,
    cli: Option<CliSurface>,
    yaml: Option<YamlSurface>,
    env: Option<EnvSurface>,
    absence: AbsencePolicy,
    validate: ExprPath,
    auto: AutoPolicy,
    /// `enum_values = fn` names a `fn(&str) -> anyhow::Result<T>` (where `T`
    /// is the declaration's inner type for an `Option<T>` field) reproducing
    /// the hand-written parser's exact rejection message; it emits a clap
    /// `value_parser` and shapes both surfaces' generated sample bindings.
    enum_values: Option<ExprPath>,
    /// The bare `wire_omits_default` key: the resolved model skip-serializes
    /// this leaf's default, so the omission test asserts wire absence plus a
    /// decode-back equality instead of comparing the serialized default
    /// against a wire value the model never emits.
    wire_omits_default: bool,
    /// `transform = fn` names a `fn(&#ty) -> #ty` applied to the authored
    /// value after validation at every store/pack site; the transform owns
    /// the stored form (the mlflow trim hooks), while the declared validator
    /// still sees the raw authored value.
    transform: Option<ExprPath>,
    /// `fold_into = (primary, fn)`: this bool leaf is a fold secondary. It
    /// keeps its clap field, YAML fragment field, descriptor, and generated
    /// tests (which target the primary's wire tail) but emits no overlay or
    /// apply segment; the primary's segments fold both surfaces' authored
    /// bools through `fn(Option<bool>, Option<bool>) -> Option<bool>`.
    fold_into: Option<(Ident, ExprPath)>,
    /// `cli_fold = <primary field>`: this CLI-only leaf is a fold-constructor
    /// member. It keeps its clap field, fragment field, descriptor, CLI
    /// validator, and generated tests (compile-success-only, the
    /// constructor's projection having no per-option wire field) but emits no
    /// overlay segment; the primary's `cli(construct = fn)` constructor reads
    /// every member's fragment field.
    cli_fold: Option<Ident>,
    /// `wire = derived` (valid only alongside yaml `apply = manual`): the
    /// leaf has no direct wire field of its own, so the generated omission,
    /// precedence, and valid-sample tests assert compile-success only.
    wire_derived: Option<Ident>,
    /// `wire = "dotted.path"`: the declared store of a hand-applied leaf.
    wire_store: Option<LitStr>,
    /// `converter_authors = ["endpoint.urls", ...]`: wire paths the CLI-only
    /// oracle converter always authors for this option even when its flag is
    /// absent (the materialized default is authored); they seed
    /// the CLI-only run's `input_config_fields`.
    converter_authors: Vec<LitStr>,
    /// `path = "absolute.OptionPath"`: the Config v2 location a CLI-only
    /// option authors when another declaration owns that key.
    path_override: Option<LitStr>,
    generated_tests: GeneratedTestExclusions,
    samples: Samples,
}

impl Parse for OptionDecl {
    fn parse(input: ParseStream) -> Result<Self> {
        let attrs = input.call(Attribute::parse_outer)?;
        let field: Ident = input.parse()?;
        input.parse::<Token![:]>()?;
        let ty: Type = input.parse()?;
        input.parse::<Token![;]>()?;

        let mut docs = Vec::new();
        let mut cfgs = Vec::new();
        let mut declaration = None;
        for attr in attrs {
            if attr.path().is_ident("option") {
                if declaration.is_some() {
                    return Err(syn::Error::new(
                        attr.span(),
                        "duplicate `#[option(...)]` attribute on one canonical option",
                    ));
                }
                declaration =
                    Some(attr.parse_args_with(Punctuated::<Meta, Token![,]>::parse_terminated)?);
            } else if attr.path().is_ident("cfg") {
                cfgs.push(attr);
            } else {
                docs.push(attr);
            }
        }
        let declaration = declaration.ok_or_else(|| {
            syn::Error::new(
                field.span(),
                format!("canonical option `{field}` is missing its `#[option(...)]` declaration"),
            )
        })?;

        let mut cli = None;
        let mut yaml = None;
        let mut env = None;
        let mut absence = None;
        let mut validate = None;
        let mut auto = None;
        let mut auto_span = None;
        let mut enum_values = None;
        let mut wire_omits_default = None;
        let mut transform = None;
        let mut fold_into = None;
        let mut cli_fold = None;
        let mut wire_derived = None;
        let mut wire_store = None;
        let mut converter_authors = Vec::new();
        let mut converter_authors_seen = false;
        let mut path_override = None;
        let mut generated_tests = None;
        let mut samples = None;
        for meta in declaration {
            match meta {
                Meta::List(list) if list.path.is_ident("cli") => {
                    if cli.is_some() {
                        return Err(syn::Error::new(
                            list.path.span(),
                            "duplicate `cli(...)` section in one canonical option declaration",
                        ));
                    }
                    cli = Some(parse_cli_surface(&list)?);
                }
                Meta::List(list) if list.path.is_ident("yaml") => {
                    if yaml.is_some() {
                        return Err(syn::Error::new(
                            list.path.span(),
                            "duplicate `yaml(...)` section in one canonical option declaration",
                        ));
                    }
                    yaml = Some(parse_yaml_surface(&list)?);
                }
                Meta::List(list) if list.path.is_ident("env") => {
                    if env.is_some() {
                        return Err(syn::Error::new(
                            list.path.span(),
                            "duplicate `env(...)` section in one canonical option declaration",
                        ));
                    }
                    env = Some(parse_env_surface(&list)?);
                }
                Meta::List(list) if list.path.is_ident("generated_tests") => {
                    if generated_tests.is_some() {
                        return Err(syn::Error::new(
                            list.span(),
                            "duplicate generated test exclusions",
                        ));
                    }
                    generated_tests = Some(list.parse_args::<GeneratedTestExclusions>()?);
                }
                Meta::List(list) if list.path.is_ident("samples") => {
                    if samples.is_some() {
                        return Err(syn::Error::new(
                            list.path.span(),
                            "duplicate `samples(...)` section in one canonical option declaration",
                        ));
                    }
                    samples = Some(parse_samples(&list)?);
                }
                Meta::List(list) => {
                    return Err(syn::Error::new(
                        list.path.span(),
                        "unknown option section (expected `cli(...)`, `yaml(...)`, `env(...)`, or `samples(...)`)",
                    ));
                }
                Meta::NameValue(nv) if nv.path.is_ident("absence") => {
                    if absence.is_some() {
                        return Err(syn::Error::new(
                            nv.path.span(),
                            "duplicate `absence` policy in one canonical option declaration",
                        ));
                    }
                    absence = Some(parse_absence_policy(&nv)?);
                }
                Meta::NameValue(nv) if nv.path.is_ident("validate") => {
                    if validate.is_some() {
                        return Err(syn::Error::new(
                            nv.path.span(),
                            "duplicate `validate` policy in one canonical option declaration",
                        ));
                    }
                    validate = Some(expect_fn_path(&nv, "validate")?);
                }
                Meta::NameValue(nv) if nv.path.is_ident("auto") => {
                    if auto.is_some() {
                        return Err(syn::Error::new(
                            nv.path.span(),
                            "duplicate `auto` policy in one canonical option declaration",
                        ));
                    }
                    auto_span = Some(nv.value.span());
                    auto = Some(parse_auto_policy(&nv)?);
                }
                Meta::NameValue(nv) if nv.path.is_ident("enum_values") => {
                    if enum_values.is_some() {
                        return Err(syn::Error::new(
                            nv.path.span(),
                            "duplicate `enum_values` policy in one canonical option declaration",
                        ));
                    }
                    enum_values = Some(expect_fn_path(&nv, "enum_values")?);
                }
                Meta::NameValue(nv) if nv.path.is_ident("transform") => {
                    if transform.is_some() {
                        return Err(syn::Error::new(
                            nv.path.span(),
                            "duplicate `transform` policy in one canonical option declaration",
                        ));
                    }
                    transform = Some(expect_fn_path(&nv, "transform")?);
                }
                Meta::NameValue(nv) if nv.path.is_ident("fold_into") => {
                    if fold_into.is_some() {
                        return Err(syn::Error::new(
                            nv.path.span(),
                            "duplicate `fold_into` policy in one canonical option declaration",
                        ));
                    }
                    fold_into = Some(parse_fold_into(&nv)?);
                }
                Meta::NameValue(nv) if nv.path.is_ident("cli_fold") => {
                    if cli_fold.is_some() {
                        return Err(syn::Error::new(
                            nv.path.span(),
                            "duplicate `cli_fold` policy in one canonical option declaration",
                        ));
                    }
                    cli_fold = Some(expect_bare_ident(&nv, "cli_fold")?);
                }
                Meta::NameValue(nv) if nv.path.is_ident("path") => {
                    if path_override.is_some() {
                        return Err(syn::Error::new(nv.path.span(), "duplicate `path` policy"));
                    }
                    path_override = Some(expect_lit_str(&nv, "path")?);
                }
                Meta::NameValue(nv) if nv.path.is_ident("wire") => {
                    if wire_derived.is_some() {
                        return Err(syn::Error::new(
                            nv.path.span(),
                            "duplicate `wire` policy in one canonical option declaration",
                        ));
                    }
                    // `wire = "dotted.path"` declares a hand-applied leaf's
                    // store below `run.cfg`: the generated tests treat it as
                    // `derived`, and the descriptor publishes the store.
                    if let Expr::Lit(ExprLit {
                        lit: Lit::Str(store),
                        ..
                    }) = &nv.value
                    {
                        wire_derived = Some(Ident::new("derived", store.span()));
                        wire_store = Some(store.clone());
                    } else {
                        let ident = expect_bare_ident(&nv, "wire")?;
                        if ident != "derived" {
                            return Err(syn::Error::new(
                                ident.span(),
                                "unknown `wire` mode (expected `derived` or a \"dotted.store\" path; the direct wire field is the default)",
                            ));
                        }
                        wire_derived = Some(ident);
                    }
                }
                Meta::NameValue(nv) if nv.path.is_ident("converter_authors") => {
                    // An empty first list parses to an empty Vec, so gate the
                    // duplicate on a dedicated flag, not the vector.
                    if converter_authors_seen {
                        return Err(syn::Error::new(
                            nv.path.span(),
                            "duplicate `converter_authors` key in one canonical option declaration",
                        ));
                    }
                    converter_authors_seen = true;
                    // `converter_authors = "a.b"` or `= ["a", "b"]`.
                    converter_authors = match &nv.value {
                        Expr::Lit(ExprLit {
                            lit: Lit::Str(leaf),
                            ..
                        }) => vec![leaf.clone()],
                        Expr::Array(array) => array
                            .elems
                            .iter()
                            .map(|elem| match elem {
                                Expr::Lit(ExprLit {
                                    lit: Lit::Str(leaf),
                                    ..
                                }) => Ok(leaf.clone()),
                                other => Err(syn::Error::new(
                                    other.span(),
                                    "`converter_authors` elements must be string literals",
                                )),
                            })
                            .collect::<Result<Vec<_>>>()?,
                        other => {
                            return Err(syn::Error::new(
                                other.span(),
                                "`converter_authors` expects a string literal or a list of string literals",
                            ));
                        }
                    };
                }
                Meta::NameValue(nv) => {
                    return Err(syn::Error::new(
                        nv.path.span(),
                        "unknown option policy (expected `absence`, `validate`, `auto`, `enum_values`, `transform`, `fold_into`, `cli_fold`, `wire`, `converter_authors`, or `path`; surfaces are `cli(...)`, `yaml(...)`, `env(...)`, `samples(...)`, and `generated_tests(...)`; `wire_omits_default` is bare)",
                    ));
                }
                Meta::Path(path) if path.is_ident("wire_omits_default") => {
                    if wire_omits_default.is_some() {
                        return Err(syn::Error::new(
                            path.span(),
                            "duplicate `wire_omits_default` key in one canonical option declaration",
                        ));
                    }
                    wire_omits_default = Some(path.span());
                }
                Meta::Path(path) => {
                    return Err(syn::Error::new(
                        path.span(),
                        "unknown bare option key (expected `cli(...)`, `yaml(...)`, `env(...)`, `samples(...)`, `generated_tests(...)`, `absence = ...`, `validate = ...`, `auto = ...`, `enum_values = ...`, `transform = ...`, `fold_into = (...)`, `cli_fold = ...`, `wire = ...`, `converter_authors = ...`, `path = ...`, or `wire_omits_default`)",
                    ));
                }
            }
        }

        if cli.is_none() && yaml.is_none() {
            return Err(syn::Error::new(
                field.span(),
                format!(
                    "canonical option `{field}` declares no source surfaces; add `cli(...)` and/or `yaml(...)`"
                ),
            ));
        }
        let absence = absence.ok_or_else(|| {
            syn::Error::new(
                field.span(),
                format!(
                    "canonical option `{field}` is missing required policy `absence` (`required`, `default(function)`, or `grouped(policy)`)"
                ),
            )
        })?;
        if wire_omits_default.is_some() && !matches!(absence, AbsencePolicy::Default(_)) {
            return Err(syn::Error::new(
                wire_omits_default.unwrap_or(field.span()),
                format!(
                    "canonical option `{field}` declares `wire_omits_default`, which modifies the `absence = default(function)` omission test"
                ),
            ));
        }
        let validate = validate.ok_or_else(|| {
            syn::Error::new(
                field.span(),
                format!(
                    "canonical option `{field}` is missing required policy `validate = <function>`"
                ),
            )
        })?;
        let auto = auto.ok_or_else(|| {
            syn::Error::new(
                field.span(),
                format!(
                    "canonical option `{field}` is missing required policy `auto` (`forbidden`, `detect(detector_id)`, or `literal`)"
                ),
            )
        })?;
        let samples = samples.ok_or_else(|| {
            syn::Error::new(
                field.span(),
                format!(
                    "canonical option `{field}` is missing required `samples(...)` descriptor test data"
                ),
            )
        })?;
        reject_samples_without_surface(&field, "cli", cli.is_none(), &samples.cli_valid)?;
        reject_samples_without_surface(&field, "cli", cli.is_none(), &samples.cli_invalid)?;
        reject_samples_without_surface(&field, "yaml", yaml.is_none(), &samples.yaml_valid)?;
        reject_samples_without_surface(&field, "yaml", yaml.is_none(), &samples.yaml_invalid)?;
        if let Some(surface) = &cli {
            // `optional_value` and `switch` reproduce the two existing
            // boolean CLI surfaces. A switch on an `Option<bool>`
            // declaration keeps the valueless plain-`bool` fragment field:
            // the declaration's `Option` expresses the resolved field's
            // nullability (YAML `null` authors omission), never the CLI
            // surface, whose presence can only author `true`.
            let restriction = match surface.shape {
                CliShape::Value => None,
                CliShape::OptionalValue if is_bool_type(&ty) => None,
                CliShape::OptionalValue => Some("`bool`"),
                CliShape::Switch
                    if is_bool_type(&ty) || option_inner_type(&ty).is_some_and(is_bool_type) =>
                {
                    None
                }
                CliShape::Switch => Some("`bool` or `Option<bool>`"),
            };
            if let Some(restriction) = restriction {
                return Err(syn::Error::new(
                    surface.long.span(),
                    format!(
                        "canonical option `{field}` declares cli shape `{}`, which is restricted to {restriction} options",
                        surface.shape.name()
                    ),
                ));
            }
            // The vector-surface keys (`num_args`, `value_delimiter`) belong
            // to `Vec<T>`/`Option<Vec<T>>` value declarations alone: a
            // switch or optional-value surface authors no collected value,
            // and a scalar value flag's cardinality is the `num_args = 1`
            // pin. Reject them anywhere else rather than emitting a dead
            // clap configuration. A declared `field = <type>` override owns
            // the fragment field's shape, so the check consults the
            // overridden type (the `model_names` CLI surface collects a
            // `Vec<String>` while the declaration's YAML type is not a
            // vector).
            let effective_cli_ty = surface.field.as_ref().unwrap_or(&ty);
            let is_vector = vector_element_type(effective_cli_ty).is_some();
            for (key, present) in [
                ("num_args", surface.num_args.is_some()),
                ("value_delimiter", surface.value_delimiter.is_some()),
            ] {
                if !present {
                    continue;
                }
                if !is_vector {
                    return Err(syn::Error::new(
                        surface.long.span(),
                        format!(
                            "canonical option `{field}` declares cli key `{key}` on a non-vector declaration; `num_args`/`value_delimiter` shape `Vec<T>` value surfaces"
                        ),
                    ));
                }
                if surface.shape != CliShape::Value {
                    return Err(syn::Error::new(
                        surface.long.span(),
                        format!(
                            "canonical option `{field}` declares cli key `{key}` on a `{}` surface, which authors no collected value",
                            surface.shape.name()
                        ),
                    ));
                }
            }
            // `field` and `pack` shape the value the CLI surface authors and
            // the payload it packs into. `field` belongs to a `value`
            // surface alone: a switch authors a fixed `true`, while an
            // optional-value surface carries its own `Option<bool>`. `pack`
            // accepts either Boolean surface as well, receiving the authored
            // `bool` after the optional value or negation fold is resolved.
            if surface.field.is_some() && surface.shape != CliShape::Value {
                return Err(syn::Error::new(
                    surface.long.span(),
                    format!(
                        "canonical option `{field}` declares cli key `field` on a `{}` surface, which authors no collected value",
                        surface.shape.name()
                    ),
                ));
            }
            // A `construct` primary owns its CLI overlay segment wholesale:
            // `pack`, `variant`, and `authored` exist to shape the generated
            // construction the constructor replaces, and an `optional_value`
            // surface's tri-state fold has no any-presence expression.
            if surface.construct.is_some() {
                for (key, present) in [
                    ("pack", surface.pack.is_some()),
                    ("variant", surface.variant.is_some()),
                    ("authored", surface.authored.is_some()),
                ] {
                    if present {
                        return Err(syn::Error::new(
                            surface.long.span(),
                            format!(
                                "canonical option `{field}` declares both cli `construct` and cli `{key}`; the constructor owns the overlay segment the key would shape"
                            ),
                        ));
                    }
                }
                if surface.shape == CliShape::OptionalValue {
                    return Err(syn::Error::new(
                        surface.long.span(),
                        format!(
                            "canonical option `{field}` declares cli `construct` on an `optional_value` surface; the any-presence gate has no presence expression for the tri-state fold"
                        ),
                    ));
                }
            }
            // A negation belongs to the boolean surfaces alone: a `switch`
            // or `optional_value` authors `true`, so its `no-…` pair authors
            // `false`. A `value` surface takes an arbitrary authored value,
            // which a valueless negation cannot express.
            if let Some(negation) = &surface.negation
                && surface.shape == CliShape::Value
            {
                return Err(syn::Error::new(
                    negation.span(),
                    format!(
                        "canonical option `{field}` declares `negation` on a `value` CLI surface, which takes an authored value a valueless negation cannot express (negation is restricted to `switch` and `optional_value`)"
                    ),
                ));
            }
            // A CLI label rides the authored payload of a label-carrying
            // overlay variant; the boolean surfaces author fixed or folded
            // `true` payloads with nothing to label.
            if let Some(label) = &surface.label
                && surface.shape != CliShape::Value
            {
                return Err(syn::Error::new(
                    label.span(),
                    format!(
                        "canonical option `{field}` declares `label` on a `{}` CLI surface, which authors no value payload to label",
                        surface.shape.name()
                    ),
                ));
            }
            if surface.shape == CliShape::Switch {
                // A switch authors no value, so hyphen-value parsing is
                // meaningless; reject the attribute rather than silently
                // emitting a dead clap configuration.
                if let Some(hyphen) = &surface.allow_hyphen_values {
                    return Err(syn::Error::new(
                        hyphen.span(),
                        format!(
                            "canonical option `{field}` declares `allow_hyphen_values` on a `switch` CLI surface, which authors no values"
                        ),
                    ));
                }
                // A switch authors no value, so value samples cannot exist;
                // reject them rather than silently skipping their tests.
                for (key, list) in [
                    ("cli_valid", &samples.cli_valid),
                    ("cli_invalid", &samples.cli_invalid),
                ] {
                    if let Some(first) = list.first() {
                        return Err(syn::Error::new(
                            first.span(),
                            format!(
                                "canonical option `{field}` declares `{key}` samples for a `switch` CLI surface, which authors no values"
                            ),
                        ));
                    }
                }
            } else {
                require_samples(&surface.long, "cli", "cli_valid", &samples.cli_valid)?;
                // A declaration
                // whose canonical validator is the unqualified
                // `accept_any_authored_value` accepts every value of its
                // type, so the negative-path CLI grammar has no honest
                // sample and `cli_invalid` may be empty. No other validator
                // gains this; a qualified spelling does not escape (fail
                // closed). `cli_valid` stays required either way: the
                // acceptance grammar remains pinned.
                if !validate.path.is_ident("accept_any_authored_value") {
                    require_samples(&surface.long, "cli", "cli_invalid", &samples.cli_invalid)?;
                }
            }
        }
        if let Some(surface) = &yaml {
            require_samples(
                &surface.canonical,
                "yaml",
                "yaml_valid",
                &samples.yaml_valid,
            )?;
            require_samples(
                &surface.canonical,
                "yaml",
                "yaml_invalid",
                &samples.yaml_invalid,
            )?;
        }
        if let AutoPolicy::Detect(detector) = &auto {
            // A detect leaf's YAML surface decodes the `auto` token through
            // the plain string grammar and the hand fold owns the provenance
            // mapping, so only `apply = manual` is honest: a standard apply
            // would run the generated assignment on the raw token.
            if let Some(surface) = &yaml
                && surface.apply_manual.is_none()
            {
                return Err(syn::Error::new(
                    auto_span.unwrap_or(field.span()),
                    format!(
                        "canonical option `{field}` declares `auto = detect(\"{}\")` with a standard (non-`manual`) YAML apply; the generated apply would assign the raw `auto` token, so a detect leaf's YAML surface must declare `apply = manual`",
                        detector.value(),
                    ),
                ));
            }
            // The generated apply runs the option-level validator on the raw
            // `auto` token before the hand fold maps it, so a strict
            // validator would silently break the declared detect policy; the
            // validator must be the unqualified `accept_any_authored_value`
            // (the same ident rule as the `cli_invalid` relaxation).
            if yaml.is_some() && !validate.path.is_ident("accept_any_authored_value") {
                return Err(syn::Error::new(
                    validate.path.span(),
                    format!(
                        "canonical option `{field}` declares `auto = detect(\"{}\")` with a YAML surface, so its validator must be `accept_any_authored_value` (the generated apply runs the validator on the raw `auto` token before the hand fold maps it)",
                        detector.value(),
                    ),
                ));
            }
            // An `enum_values` parser already owns both surfaces' decoding,
            // leaving no honest `auto` token path (the same reason
            // `transform` rejects the combination below).
            if enum_values.is_some() {
                return Err(syn::Error::new(
                    auto_span.unwrap_or(field.span()),
                    format!(
                        "canonical option `{field}` declares both `auto = detect(\"{}\")` and `enum_values`; the enum parser already owns both surfaces' decoding, so no honest `auto` token path exists",
                        detector.value(),
                    ),
                ));
            }
        }
        if let Some(transform) = &transform {
            // The transform hook owns the stored form of a scalar authored
            // value. A switch authors no value; a vector declaration's
            // per-entry shaping is a different hook (undesigned); an
            // `enum_values` parser already owns both surfaces' decoding.
            if let Some(surface) = &cli
                && surface.shape == CliShape::Switch
            {
                return Err(syn::Error::new(
                    transform.path.span(),
                    format!(
                        "canonical option `{field}` declares `transform` on a `switch` CLI surface, which authors no value to transform"
                    ),
                ));
            }
            if vector_element_type(&ty).is_some() {
                return Err(syn::Error::new(
                    transform.path.span(),
                    format!(
                        "canonical option `{field}` declares `transform` on a vector declaration; per-entry value shaping is a different hook"
                    ),
                ));
            }
            if enum_values.is_some() {
                return Err(syn::Error::new(
                    transform.path.span(),
                    format!(
                        "canonical option `{field}` declares both `transform` and `enum_values`; the enum parser already owns both surfaces' decoding"
                    ),
                ));
            }
            // A `pack` or `construct` replaces the CLI value path the
            // transform shapes, so the two surfaces would store the value
            // differently.
            if let Some(surface) = &cli
                && (surface.pack.is_some() || surface.construct.is_some())
            {
                return Err(syn::Error::new(
                    transform.path.span(),
                    format!(
                        "canonical option `{field}` declares `transform` with a cli `pack` or `construct`, which bypasses the transform on the CLI surface"
                    ),
                ));
            }
            // A manual YAML apply stores the authored value by hand, which
            // bypasses the generated transform the CLI surface applies.
            if yaml
                .as_ref()
                .is_some_and(|yaml| yaml.apply_manual.is_some())
            {
                return Err(syn::Error::new(
                    transform.path.span(),
                    format!(
                        "canonical option `{field}` declares `transform` with a yaml `apply = manual`; the hand-written YAML apply would store the untransformed value"
                    ),
                ));
            }
        }
        if let Some((primary, _fold_fn)) = &fold_into {
            // The fold secondary merges authored bools into the primary: a
            // `bool` declaration with a `switch` CLI surface (its flag can
            // only author `true`) and a YAML surface, carrying no negation
            // (a negated fold pair is the inverse direction, undesigned).
            if !is_bool_type(&ty) {
                return Err(syn::Error::new(
                    field.span(),
                    format!(
                        "canonical option `{field}` declares `fold_into` on a non-bool declaration; the fold merges authored bools"
                    ),
                ));
            }
            match &cli {
                Some(surface) if surface.shape == CliShape::Switch => {}
                _ => {
                    return Err(syn::Error::new(
                        primary.span(),
                        format!(
                            "canonical option `{field}` declares `fold_into` without a `switch` CLI surface; the fold's CLI half adapts switch flags via `.then_some(true)`"
                        ),
                    ));
                }
            }
            if yaml.is_none() {
                return Err(syn::Error::new(
                    primary.span(),
                    format!(
                        "canonical option `{field}` declares `fold_into` without a YAML surface; the fold merges both surfaces' authored bools"
                    ),
                ));
            }
            if let Some(surface) = &cli
                && let Some(negation) = &surface.negation
            {
                return Err(syn::Error::new(
                    negation.span(),
                    format!(
                        "canonical option `{field}` declares both `fold_into` and `negation`; a negated fold pair is the inverse direction and is not supported"
                    ),
                ));
            }
        }
        if let Some(primary) = &cli_fold {
            // A fold-constructor member is CLI-only: its authored value is
            // consumed by the primary's hand-written constructor, so it
            // carries no YAML surface, no negation (the constructor reads the
            // affirm fragment field), and no `pack`/`variant`/`construct`
            // keys (the member emits no overlay segment for them to shape).
            if yaml.is_some() {
                return Err(syn::Error::new(
                    primary.span(),
                    format!(
                        "canonical option `{field}` declares `cli_fold` with a YAML surface; the fold constructor consumes CLI-authored values only"
                    ),
                ));
            }
            let Some(surface) = &cli else {
                return Err(syn::Error::new(
                    primary.span(),
                    format!(
                        "canonical option `{field}` declares `cli_fold` without a CLI surface; the fold constructor reads the member's CLI fragment field"
                    ),
                ));
            };
            if let Some(negation) = &surface.negation {
                return Err(syn::Error::new(
                    negation.span(),
                    format!(
                        "canonical option `{field}` declares both `cli_fold` and `negation`; the fold constructor reads the member's affirm fragment field"
                    ),
                ));
            }
            for (key, present) in [
                ("pack", surface.pack.is_some()),
                ("variant", surface.variant.is_some()),
                ("construct", surface.construct.is_some()),
            ] {
                if present {
                    return Err(syn::Error::new(
                        primary.span(),
                        format!(
                            "canonical option `{field}` declares both `cli_fold` and cli `{key}`; a fold-constructor member emits no overlay segment for the key to shape"
                        ),
                    ));
                }
            }
        }
        if let Some(derived) = &wire_derived {
            // `wire = derived` marks a leaf with no direct wire field. A
            // YAML-surfaced leaf may declare it only when its YAML apply is
            // hand-written (a generated apply implies a direct wire field); a
            // CLI-only option may declare it outright (the fold-constructor
            // family's members and packed projections carry no wire field of
            // their own).
            let yaml_generated_apply = yaml
                .as_ref()
                .is_some_and(|surface| surface.apply_manual.is_none());
            if yaml_generated_apply {
                return Err(syn::Error::new(
                    derived.span(),
                    format!(
                        "canonical option `{field}` declares `wire = derived` on a YAML-surfaced option without yaml `apply = manual`; a generated apply implies a direct wire field"
                    ),
                ));
            }
        }

        Ok(Self {
            docs,
            cfgs,
            field,
            ty,
            cli,
            yaml,
            env,
            absence,
            validate,
            auto,
            enum_values,
            wire_omits_default: wire_omits_default.is_some(),
            transform,
            fold_into,
            cli_fold,
            wire_derived,
            wire_store,
            converter_authors,
            path_override,
            generated_tests: generated_tests.unwrap_or_default(),
            samples,
        })
    }
}

fn reject_samples_without_surface(
    field: &Ident,
    surface: &str,
    surface_absent: bool,
    samples: &[LitStr],
) -> Result<()> {
    if surface_absent && !samples.is_empty() {
        return Err(syn::Error::new(
            samples[0].span(),
            format!(
                "canonical option `{field}` declares `{surface}` samples without a `{surface}(...)` surface"
            ),
        ));
    }
    Ok(())
}

fn require_samples(spelling: &LitStr, surface: &str, key: &str, samples: &[LitStr]) -> Result<()> {
    if samples.is_empty() {
        return Err(syn::Error::new(
            spelling.span(),
            format!(
                "the `{surface}` surface requires non-empty `samples({key} = [...])` descriptor test data"
            ),
        ));
    }
    Ok(())
}

fn expect_lit_str(nv: &MetaNameValue, key: &str) -> Result<LitStr> {
    match &nv.value {
        Expr::Lit(ExprLit {
            lit: Lit::Str(value),
            ..
        }) => Ok(value.clone()),
        other => Err(syn::Error::new(
            other.span(),
            format!("`{key}` expects a string literal"),
        )),
    }
}

fn expect_fn_path(nv: &MetaNameValue, key: &str) -> Result<ExprPath> {
    match &nv.value {
        Expr::Path(path) => Ok(path.clone()),
        other => Err(syn::Error::new(
            other.span(),
            format!("`{key}` expects the path of a named Rust function"),
        )),
    }
}

/// Extract a bare identifier value (`key = ident`) from a name-value meta,
/// used by the mode spellings (`wire = derived`).
fn expect_bare_ident(nv: &MetaNameValue, key: &str) -> Result<Ident> {
    match &nv.value {
        Expr::Path(path) => match path.path.get_ident() {
            Some(ident) => Ok(ident.clone()),
            None => Err(syn::Error::new(
                path.span(),
                format!("`{key}` expects a bare identifier"),
            )),
        },
        other => Err(syn::Error::new(
            other.span(),
            format!("`{key}` expects a bare identifier"),
        )),
    }
}

/// Parse `fold_into = (primary, fold_fn)`: the primary field ident and the
/// `fn(Option<bool>, Option<bool>) -> Option<bool>` path the primary's
/// overlay/apply segments fold both authored bools through.
fn parse_fold_into(nv: &MetaNameValue) -> Result<(Ident, ExprPath)> {
    let shape_error = |span: proc_macro2::Span| {
        syn::Error::new(
            span,
            "`fold_into` expects `(primary, fold_fn)`: the primary field ident and a `fn(Option<bool>, Option<bool>) -> Option<bool>`",
        )
    };
    let Expr::Tuple(tuple) = &nv.value else {
        return Err(shape_error(nv.value.span()));
    };
    if tuple.elems.len() != 2 {
        return Err(shape_error(nv.value.span()));
    }
    let mut elems = tuple.elems.iter();
    let primary = match elems.next() {
        Some(Expr::Path(path)) => match path.path.get_ident() {
            Some(ident) => ident.clone(),
            None => return Err(shape_error(path.span())),
        },
        Some(other) => return Err(shape_error(other.span())),
        None => return Err(shape_error(nv.value.span())),
    };
    let fold_fn = match elems.next() {
        Some(Expr::Path(path)) => path.clone(),
        Some(other) => return Err(shape_error(other.span())),
        None => return Err(shape_error(nv.value.span())),
    };
    Ok((primary, fold_fn))
}

fn expect_lit_str_array(nv: &MetaNameValue, key: &str) -> Result<Vec<LitStr>> {
    let Expr::Array(array) = &nv.value else {
        return Err(syn::Error::new(
            nv.value.span(),
            format!("`{key}` expects a list of string literals"),
        ));
    };
    array
        .elems
        .iter()
        .map(|elem| match elem {
            Expr::Lit(ExprLit {
                lit: Lit::Str(value),
                ..
            }) => Ok(value.clone()),
            other => Err(syn::Error::new(
                other.span(),
                format!("`{key}` entries must be string literals"),
            )),
        })
        .collect()
}

/// Parse `key = [("k", "v"), …]`: the `(key, sample)` string-literal pairs a
/// companion list is spelled with.
fn expect_lit_str_pairs(nv: &MetaNameValue, key: &str) -> Result<Vec<(LitStr, LitStr)>> {
    let shape_error = |span: proc_macro2::Span| {
        syn::Error::new(
            span,
            format!("`{key}` expects a list of `(key, sample)` string-literal pairs"),
        )
    };
    let Expr::Array(array) = &nv.value else {
        return Err(shape_error(nv.value.span()));
    };
    array
        .elems
        .iter()
        .map(|elem| {
            let Expr::Tuple(tuple) = elem else {
                return Err(shape_error(elem.span()));
            };
            if tuple.elems.len() != 2 {
                return Err(shape_error(tuple.span()));
            }
            let literal = |elem: &Expr| match elem {
                Expr::Lit(ExprLit {
                    lit: Lit::Str(value),
                    ..
                }) => Ok(value.clone()),
                other => Err(shape_error(other.span())),
            };
            let mut elems = tuple.elems.iter();
            let pair = (
                literal(elems.next().expect("two tuple elements"))?,
                literal(elems.next().expect("two tuple elements"))?,
            );
            Ok(pair)
        })
        .collect()
}

fn parse_cli_surface(list: &MetaList) -> Result<CliSurface> {
    let surface =
        list.parse_args_with(|input: ParseStream| list::parse_cli(input, list.span(), true))?;
    let shape = match surface.shape {
        list::Shape::Value => CliShape::Value,
        list::Shape::OptionalValue => CliShape::OptionalValue,
        list::Shape::Switch => CliShape::Switch,
        list::Shape::Repeated | list::Shape::Plain => {
            return Err(syn::Error::new(
                list.span(),
                "scalar owners require value, optional_value, or switch",
            ));
        }
    };
    Ok(CliSurface {
        long: surface.long,
        help: surface.help,
        heading: surface.heading,
        validate: surface.validate,
        shape,
        visible_aliases: surface.visible_aliases,
        allow_hyphen_values: surface.allow_hyphen_values,
        value_parser: surface.value_parser,
        num_args: surface.num_args,
        value_delimiter: surface.value_delimiter,
        negation: surface.negation,
        negation_help: surface.negation_help,
        label: surface.label,
        short: surface.short,
        variant: surface.variant,
        pack: surface.pack,
        field: surface.field,
        construct: surface.construct,
        authored: surface.authored,
    })
}

/// Validate field spellings before serde code generation.
fn validate_yaml_spelling(key: &LitStr) -> Result<()> {
    if key.value().is_empty() || key.value().chars().any(char::is_whitespace) {
        return Err(syn::Error::new(
            key.span(),
            "YAML keys must be nonempty and contain no whitespace",
        ));
    }
    Ok(())
}

/// Preserve the display spelling used by the environment listing.
fn env_display_path(path: &LitStr) -> LitStr {
    let value = path.value();
    let display = value.strip_prefix("benchmark.").unwrap_or(&value);
    LitStr::new(&display.replacen("datasets[].", "dataset.", 1), path.span())
}

fn parse_yaml_surface(list: &MetaList) -> Result<YamlSurface> {
    let metas = list.parse_args_with(Punctuated::<Meta, Token![,]>::parse_terminated)?;
    let mut canonical = None;
    let mut aliases = None;
    let mut deserialize_with = None;
    let mut omission_body = None;
    let mut apply_manual = None;
    for meta in metas {
        match meta {
            Meta::NameValue(nv) if nv.path.is_ident("canonical") => {
                if canonical.is_some() {
                    return Err(syn::Error::new(
                        nv.path.span(),
                        "duplicate yaml surface key `canonical`",
                    ));
                }
                canonical = Some(expect_lit_str(&nv, "canonical")?)
            }
            Meta::NameValue(nv) if nv.path.is_ident("aliases") => {
                if aliases.is_some() {
                    return Err(syn::Error::new(
                        nv.path.span(),
                        "duplicate yaml surface key `aliases`",
                    ));
                }
                let parsed = expect_lit_str_array(&nv, "aliases")?;
                // The scalar grammar accepts flat alias spellings only: a
                // dotted alias would emit a literal `a.b` key (nested member
                // aliases are the section machinery's, see the list grammar).
                for alias in &parsed {
                    if alias.value().contains('.') {
                        return Err(syn::Error::new(
                            alias.span(),
                            "yaml `aliases` on a scalar owner must be flat spellings (a dotted alias emits a literal `a.b` key)",
                        ));
                    }
                }
                aliases = Some(parsed)
            }
            Meta::NameValue(nv) if nv.path.is_ident("deserialize_with") => {
                if deserialize_with.is_some() {
                    return Err(syn::Error::new(
                        nv.path.span(),
                        "duplicate yaml surface key `deserialize_with`",
                    ));
                }
                deserialize_with = Some(expect_fn_path(&nv, "deserialize_with")?);
            }
            Meta::NameValue(nv) if nv.path.is_ident("omission_body") => {
                if omission_body.is_some() {
                    return Err(syn::Error::new(
                        nv.path.span(),
                        "duplicate yaml surface key `omission_body`",
                    ));
                }
                omission_body = Some(expect_lit_str(&nv, "omission_body")?);
            }
            Meta::NameValue(nv) if nv.path.is_ident("apply") => {
                if apply_manual.is_some() {
                    return Err(syn::Error::new(
                        nv.path.span(),
                        "duplicate yaml surface key `apply`",
                    ));
                }
                let ident = expect_bare_ident(&nv, "apply")?;
                if ident != "manual" {
                    return Err(syn::Error::new(
                        ident.span(),
                        "unknown yaml `apply` mode (expected `manual`; the generated apply is the default)",
                    ));
                }
                apply_manual = Some(ident);
            }
            other => {
                return Err(syn::Error::new(
                    other.span(),
                    "unknown yaml surface key (expected `canonical`, `aliases`, `deserialize_with`, `omission_body`, or `apply`)",
                ));
            }
        }
    }
    let canonical = canonical.ok_or_else(|| {
        syn::Error::new(
            list.path.span(),
            "yaml surface requires `canonical = \"<key>\"`",
        )
    })?;
    validate_yaml_spelling(&canonical)?;
    let aliases = with_case_counterpart(&canonical, aliases.unwrap_or_default());
    for alias in &aliases {
        validate_yaml_spelling(alias)?;
    }
    Ok(YamlSurface {
        canonical,
        aliases,
        deserialize_with,
        omission_body,
        apply_manual,
    })
}

/// The other case spelling of a Config-v2 key, as the oracle accepts it:
/// every oracle config model is `BaseConfig(alias_generator=to_camel,
/// populate_by_name=True)`, so each field decodes under both its snake_case
/// name and its camelCase alias. `snake_case` maps to pydantic's `to_camel`
/// and `camelCase` back to snake; a single-word key has no counterpart.
fn case_counterpart(key: &str) -> Option<String> {
    let counterpart = if key.contains('_') {
        let mut out = String::with_capacity(key.len());
        let mut upper = false;
        for ch in key.chars() {
            if ch == '_' {
                upper = !out.is_empty();
            } else if upper {
                out.extend(ch.to_uppercase());
                upper = false;
            } else {
                out.push(ch);
            }
        }
        out
    } else if key.chars().any(|ch| ch.is_ascii_uppercase()) {
        snake_case(key)
    } else {
        return None;
    };
    (counterpart != key).then_some(counterpart)
}

/// Declared aliases plus the generated case counterpart of the canonical
/// key's leaf segment (see [`case_counterpart`]); a counterpart already
/// declared is not repeated.
pub(crate) fn with_case_counterpart(canonical: &LitStr, mut aliases: Vec<LitStr>) -> Vec<LitStr> {
    let value = canonical.value();
    let leaf = value.rsplit('.').next().unwrap_or(&value);
    if let Some(counterpart) = case_counterpart(leaf)
        && !aliases.iter().any(|alias| alias.value() == counterpart)
    {
        aliases.push(LitStr::new(&counterpart, canonical.span()));
    }
    aliases
}

/// `env(var = "AIPERF_...", type_hint = "...", apply = fn, host_local, fallback)`:
/// the option's environment-variable surface. `apply` names the
/// `fn(&str, &mut PartialCanonicalPlan) -> Result<(), EnvError>` that parses
/// the variable's declared grammar and pushes the option's overlay.
struct EnvSurface {
    var: LitStr,
    type_hint: LitStr,
    apply: ExprPath,
    host_local: bool,
    /// The variable only fills an unauthored value (`CLI > YAML > env >
    /// default`) instead of overriding YAML. This selects the generated
    /// precedence tests only: the plan replay owns the runtime behavior, and
    /// those tests fail when the declaration and the replay disagree.
    fallback: bool,
}

fn parse_env_surface(list: &MetaList) -> Result<EnvSurface> {
    list.parse_args_with(|input: ParseStream| parse_env_stream(input, list.span()))
}

/// Parse one `env(var = "...", type_hint = "...", apply = fn, host_local,
/// fallback)` surface; both expanders share this grammar.
fn parse_env_stream(input: ParseStream, span: proc_macro2::Span) -> Result<EnvSurface> {
    let mut var = None;
    let mut type_hint = None;
    let mut apply = None;
    let mut host_local = false;
    let mut fallback = false;
    let mut seen = ::std::collections::BTreeSet::new();
    while !input.is_empty() {
        let key: Ident = input.parse()?;
        if !seen.insert(key.to_string()) {
            return Err(syn::Error::new(
                key.span(),
                format!("duplicate env surface key `{key}`"),
            ));
        }
        match key.to_string().as_str() {
            "var" => {
                input.parse::<Token![=]>()?;
                var = Some(input.parse::<LitStr>()?);
            }
            "type_hint" => {
                input.parse::<Token![=]>()?;
                type_hint = Some(input.parse::<LitStr>()?);
            }
            "apply" => {
                input.parse::<Token![=]>()?;
                apply = Some(input.parse::<ExprPath>()?);
            }
            "host_local" => host_local = true,
            "fallback" => fallback = true,
            other => {
                return Err(syn::Error::new(
                    key.span(),
                    format!(
                        "unknown env key `{other}` (expected var, type_hint, apply, host_local, fallback)"
                    ),
                ));
            }
        }
        if !input.is_empty() {
            input.parse::<Token![,]>()?;
        }
    }
    let missing = |key: &str| syn::Error::new(span, format!("env surface requires `{key}`"));
    let var = var.ok_or_else(|| missing("var"))?;
    let name = var.value();
    if !name.starts_with("AIPERF_")
        || name.len() == "AIPERF_".len()
        || !name
            .bytes()
            .all(|byte| byte.is_ascii_uppercase() || byte.is_ascii_digit() || byte == b'_')
    {
        return Err(syn::Error::new(
            var.span(),
            "env `var` must be a nonempty AIPERF_-prefixed uppercase variable name",
        ));
    }
    Ok(EnvSurface {
        var,
        type_hint: type_hint.ok_or_else(|| missing("type_hint"))?,
        apply: apply.ok_or_else(|| missing("apply"))?,
        host_local,
        fallback,
    })
}

fn parse_samples(list: &MetaList) -> Result<Samples> {
    let metas = list.parse_args_with(Punctuated::<Meta, Token![,]>::parse_terminated)?;
    let mut cli_valid = None;
    let mut cli_companion = None;
    let mut cli_invalid = None;
    let mut yaml_valid = None;
    let mut yaml_companion = None;
    let mut yaml_invalid = None;
    for meta in metas {
        match meta {
            Meta::NameValue(nv) if nv.path.is_ident("cli_valid") => {
                if cli_valid.is_some() {
                    return Err(syn::Error::new(
                        nv.path.span(),
                        "duplicate samples key `cli_valid`",
                    ));
                }
                cli_valid = Some(expect_lit_str_array(&nv, "cli_valid")?)
            }
            Meta::NameValue(nv) if nv.path.is_ident("cli_companion") => {
                if cli_companion.is_some() {
                    return Err(syn::Error::new(
                        nv.path.span(),
                        "duplicate samples key `cli_companion`",
                    ));
                }
                cli_companion = Some(expect_lit_str_array(&nv, "cli_companion")?)
            }
            Meta::NameValue(nv) if nv.path.is_ident("cli_invalid") => {
                if cli_invalid.is_some() {
                    return Err(syn::Error::new(
                        nv.path.span(),
                        "duplicate samples key `cli_invalid`",
                    ));
                }
                cli_invalid = Some(expect_lit_str_array(&nv, "cli_invalid")?)
            }
            Meta::NameValue(nv) if nv.path.is_ident("yaml_valid") => {
                if yaml_valid.is_some() {
                    return Err(syn::Error::new(
                        nv.path.span(),
                        "duplicate samples key `yaml_valid`",
                    ));
                }
                yaml_valid = Some(expect_lit_str_array(&nv, "yaml_valid")?)
            }
            Meta::NameValue(nv) if nv.path.is_ident("yaml_companion") => {
                if yaml_companion.is_some() {
                    return Err(syn::Error::new(
                        nv.path.span(),
                        "duplicate samples key `yaml_companion`",
                    ));
                }
                yaml_companion = Some(expect_lit_str_pairs(&nv, "yaml_companion")?)
            }
            Meta::NameValue(nv) if nv.path.is_ident("yaml_invalid") => {
                if yaml_invalid.is_some() {
                    return Err(syn::Error::new(
                        nv.path.span(),
                        "duplicate samples key `yaml_invalid`",
                    ));
                }
                yaml_invalid = Some(expect_lit_str_array(&nv, "yaml_invalid")?)
            }
            other => {
                return Err(syn::Error::new(
                    other.span(),
                    "unknown samples key (expected `cli_valid`, `cli_companion`, `cli_invalid`, `yaml_valid`, `yaml_companion`, or `yaml_invalid`)",
                ));
            }
        }
    }
    Ok(Samples {
        cli_valid: cli_valid.unwrap_or_default(),
        cli_companion: cli_companion.unwrap_or_default(),
        cli_invalid: cli_invalid.unwrap_or_default(),
        yaml_valid: yaml_valid.unwrap_or_default(),
        yaml_companion: yaml_companion.unwrap_or_default(),
        yaml_invalid: yaml_invalid.unwrap_or_default(),
    })
}

fn parse_absence_policy(nv: &MetaNameValue) -> Result<AbsencePolicy> {
    match &nv.value {
        Expr::Path(path) if path.path.is_ident("required") => Ok(AbsencePolicy::Required),
        Expr::Call(call) => {
            let Expr::Path(func) = &*call.func else {
                return Err(syn::Error::new(
                    call.func.span(),
                    "absence policy must be one of `required`, `default(function)`, or `grouped(policy)`",
                ));
            };
            let mut args = call.args.iter();
            let (Some(Expr::Path(policy)), None) = (args.next(), args.next()) else {
                return Err(syn::Error::new(
                    call.paren_token.span.join(),
                    "absence policy takes exactly one function or policy path",
                ));
            };
            if func.path.is_ident("default") {
                Ok(AbsencePolicy::Default(policy.clone()))
            } else if func.path.is_ident("grouped") {
                Ok(AbsencePolicy::Grouped(policy.clone()))
            } else {
                Err(syn::Error::new(
                    func.path.span(),
                    "absence policy must be one of `required`, `default(function)`, or `grouped(policy)`",
                ))
            }
        }
        other => Err(syn::Error::new(
            other.span(),
            "absence policy must be one of `required`, `default(function)`, or `grouped(policy)`",
        )),
    }
}

/// The snake_case spellings of the `DetectionTarget` arms a `detect(id)`
/// identity may name (the identity binding). The macro crate cannot import
/// the enum from the CLI crate, so the binding is a duplicated string list;
/// unknown identities fail closed at declaration time naming this set.
const DETECTION_TARGET_IDENTITIES: [&str; 6] = [
    "endpoint_urls",
    "tokenizer_name",
    "transport",
    "gpu_telemetry_enabled",
    "server_metrics_enabled",
    "phase_kind",
];

fn parse_auto_policy(nv: &MetaNameValue) -> Result<AutoPolicy> {
    match &nv.value {
        Expr::Path(path) if path.path.is_ident("forbidden") => Ok(AutoPolicy::Forbidden),
        Expr::Path(path) if path.path.is_ident("literal") => Ok(AutoPolicy::Literal),
        Expr::Call(call) => {
            let Expr::Path(func) = &*call.func else {
                return Err(syn::Error::new(
                    call.func.span(),
                    "auto policy must be one of `forbidden`, `detect(detector_id)`, or `literal`",
                ));
            };
            if !func.path.is_ident("detect") {
                return Err(syn::Error::new(
                    func.path.span(),
                    "auto policy must be one of `forbidden`, `detect(detector_id)`, or `literal`",
                ));
            }
            if call.args.is_empty() {
                return Err(syn::Error::new(
                    call.paren_token.span.join(),
                    "auto policy `detect` requires a detector identity, e.g. `detect(\"endpoint_urls\")`",
                ));
            }
            let mut args = call.args.iter();
            let (
                Some(Expr::Lit(ExprLit {
                    lit: Lit::Str(detector),
                    ..
                })),
                None,
            ) = (args.next(), args.next())
            else {
                return Err(syn::Error::new(
                    call.paren_token.span.join(),
                    "auto policy `detect` takes exactly one detector identity string",
                ));
            };
            if !DETECTION_TARGET_IDENTITIES.contains(&detector.value().as_str()) {
                return Err(syn::Error::new(
                    detector.span(),
                    format!(
                        "auto policy `detect(\"{}\")` names no detection target; the supported identities are: {}",
                        detector.value(),
                        DETECTION_TARGET_IDENTITIES.join(", "),
                    ),
                ));
            }
            Ok(AutoPolicy::Detect(detector.clone()))
        }
        other => Err(syn::Error::new(
            other.span(),
            "auto policy must be one of `forbidden`, `detect(detector_id)`, or `literal`",
        )),
    }
}

/// snake_case field identifier for the generated Clap fragment member. The
/// long spelling is the declaration's CLI identity, so the fragment member is
/// derived from it rather than duplicating a second spelling.
fn cli_field_ident(cli: &CliSurface) -> Result<Ident> {
    cli_field_ident_for_long(&cli.long)
}

/// snake_case field identifier derived from one CLI long spelling (the affirm
/// field's `long`, or a negation's `no-…` long).
fn cli_field_ident_for_long(long: &LitStr) -> Result<Ident> {
    let spelling = long.value();
    let snake = spelling.replace('-', "_");
    let mut chars = spelling.chars();
    let starts_with_letter = chars.next().is_some_and(|c| c.is_ascii_lowercase());
    let kebab_body = chars.all(|c| c == '-' || c.is_ascii_lowercase() || c.is_ascii_digit());
    let no_empty_segments = !spelling.split('-').any(str::is_empty);
    if !starts_with_letter || !kebab_body || !no_empty_segments {
        return Err(syn::Error::new(
            long.span(),
            "cli `long` spelling must be kebab-case ASCII: a leading lowercase letter, then letters, digits, and `-`",
        ));
    }
    // `format_ident!` panics on a non-identifier, and a Rust keyword would
    // fail later as an expansion parse error with an unhelpful span; reject
    // both here at the declaring spelling. After the checks above only a
    // keyword can fail to parse.
    if syn::parse_str::<Ident>(&snake).is_err() {
        return Err(syn::Error::new(
            long.span(),
            format!(
                "cli `long` spelling derives `{snake}`, a Rust keyword that cannot name the generated Clap field"
            ),
        ));
    }
    Ok(format_ident!("{snake}"))
}

/// The any-presence expression for one CLI surface's fragment field: a switch
/// is present when its flag is set, a plain-`Vec` value surface when its vec
/// is non-empty (the same surface as the generated overlay segment's gate),
/// and any other value surface when the `Option` is `Some`. Used by the
/// fold-constructor primary's any-presence gate across the primary and its
/// `cli_fold` members.
fn cli_presence_tokens(
    fragment_field: &Ident,
    cli: &CliSurface,
    ty: &Type,
) -> proc_macro2::TokenStream {
    match cli.shape {
        CliShape::Switch => quote!(self.#fragment_field),
        CliShape::Value => {
            let effective_ty = cli.field.as_ref().unwrap_or(ty);
            let is_plain_vec = vector_element_type(effective_ty).is_some()
                && option_inner_type(effective_ty).is_none();
            if is_plain_vec {
                quote!(!self.#fragment_field.is_empty())
            } else {
                quote!(self.#fragment_field.is_some())
            }
        }
        CliShape::OptionalValue => quote!(self.#fragment_field.is_some()),
    }
}

/// snake_case → PascalCase for a declared identifier part (the shared
/// converter; the proc-macro grammar is ASCII identifiers).
pub(crate) fn snake_to_pascal(name: &str) -> String {
    let mut camel = String::new();
    for part in name.split('_') {
        let mut chars = part.chars();
        if let Some(first) = chars.next() {
            camel.extend(first.to_uppercase());
            camel.push_str(chars.as_str());
        }
    }
    camel
}

/// CamelCase owner-local overlay variant for a canonical field name.
fn variant_ident(field: &Ident) -> Ident {
    let camel = snake_to_pascal(&field.to_string());
    format_ident!("{camel}", span = field.span())
}

/// The parsed shape of one declared canonical YAML key. A flat key decodes
/// as a field of the owner's top-level fragment; a `<section>.<leaf>` key
/// (exactly one dot) decodes as a leaf of a generated one-level nested
/// section fragment — the deepest nesting the grammar supports.
#[derive(Clone)]
struct YamlKey {
    /// The full declared canonical key (also the descriptor spelling).
    canonical: LitStr,
    /// The leaf segment as authored (the whole key when flat).
    leaf: LitStr,
    /// Field ident for the leaf on its fragment struct: the declared field
    /// for a flat key, the derived snake_case leaf segment for a nested key.
    leaf_ident: Ident,
    /// The nested section, when declared: the authored section key, the
    /// derived snake_case section field ident on the top-level fragment, and
    /// the generated nested fragment struct ident.
    section: Option<(LitStr, Ident, Ident)>,
}

/// One YAML-surfaced option plus its parsed key shape, collected during the
/// per-option pass and emitted (flat or section-grouped) after it.
struct YamlEntry<'a> {
    option: &'a OptionDecl,
    yaml: &'a YamlSurface,
    key: YamlKey,
}

/// snake_case field ident for one camelCase or snake_case YAML key segment:
/// `steadyState` derives `steady_state`, `hybridLatency` derives
/// `hybrid_latency`, and already-snake segments pass through.
fn yaml_segment_ident(segment: &str, span: proc_macro2::Span) -> Result<Ident> {
    let mut chars = segment.chars();
    if !chars.next().is_some_and(|c| c.is_ascii_lowercase()) {
        return Err(syn::Error::new(
            span,
            format!(
                "canonical YAML key segment `{segment}` must start with a lowercase ASCII letter"
            ),
        ));
    }
    if !segment
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '_')
    {
        return Err(syn::Error::new(
            span,
            format!(
                "canonical YAML key segment `{segment}` must be alphanumeric camelCase or snake_case ASCII"
            ),
        ));
    }
    let snake = snake_case(segment);
    // As in `cli_field_ident`, reject a derived keyword here at the declaring
    // key rather than surfacing an expansion parse error with an unhelpful
    // span. After the checks above only a keyword can fail to parse.
    if syn::parse_str::<Ident>(&snake).is_err() {
        return Err(syn::Error::new(
            span,
            format!(
                "canonical YAML key segment `{segment}` derives `{snake}`, a Rust keyword that cannot name a generated field"
            ),
        ));
    }
    Ok(format_ident!("{snake}", span = span))
}

/// Parse a declared canonical YAML key into its flat or one-section-nested
/// shape. Flat keys are accepted verbatim (the declaration's field ident
/// names the fragment member, matching the pre-nesting grammar exactly);
/// nested keys validate and derive both segment idents. Deeper nesting is
/// rejected: no resolved owner model needs it yet, and the generated
/// section-grouped apply is deliberately the only nesting machinery.
fn yaml_key(field: &Ident, yaml: &YamlSurface, yaml_struct: &str) -> Result<YamlKey> {
    let canonical = yaml.canonical.clone();
    let value = canonical.value();
    let segments: Vec<&str> = value.split('.').collect();
    match segments.as_slice() {
        [_flat] => Ok(YamlKey {
            leaf: canonical.clone(),
            leaf_ident: field.clone(),
            canonical,
            section: None,
        }),
        [section, leaf] => {
            let section_ident = yaml_segment_ident(section, canonical.span())?;
            let leaf_ident = yaml_segment_ident(leaf, canonical.span())?;
            // `CanonicalMetricsYaml` + `steadyState` derives
            // `CanonicalMetricsSteadyStateYaml`; the owner prefix keeps the
            // section fragment unique among one owner's blocks.
            let owner_prefix = yaml_struct.strip_suffix("Yaml").unwrap_or(yaml_struct);
            let section_camel = {
                let mut chars = section.chars();
                match chars.next() {
                    Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
                    None => String::new(),
                }
            };
            Ok(YamlKey {
                canonical,
                leaf: LitStr::new(leaf, yaml.canonical.span()),
                leaf_ident,
                section: Some((
                    LitStr::new(section, yaml.canonical.span()),
                    section_ident,
                    format_ident!("{owner_prefix}{section_camel}Yaml"),
                )),
            })
        }
        _ => Err(syn::Error::new(
            canonical.span(),
            format!(
                "canonical YAML key `{value}` nests more than one section deep; the grammar supports flat keys and one-level `<section>.<leaf>` keys"
            ),
        )),
    }
}

fn path_literal(path: &ExprPath) -> LitStr {
    LitStr::new(&quote!(#path).to_string().replace(' ', ""), path.span())
}

/// Whether the declared value type is syntactically `bool`.
fn is_bool_type(ty: &Type) -> bool {
    let Type::Path(path) = ty else {
        return false;
    };
    path.qself.is_none() && path.path.segments.len() == 1 && path.path.segments[0].ident == "bool"
}

/// Whether the declared type is syntactically the bare `String` path. A
/// generated `auto`-token mapping compares the fragment field against the
/// exact token, which only this shape supports.
fn is_string_type(ty: &Type) -> bool {
    let Type::Path(path) = ty else {
        return false;
    };
    path.qself.is_none() && path.path.segments.len() == 1 && path.path.segments[0].ident == "String"
}

/// Whether the declared value type is syntactically `String` or
/// `Option<String>` — the two string-typed declarations a `group(...)`
/// `conditional_nonempty` anchor can carry.
fn is_string_typed(ty: &Type) -> bool {
    is_string_type(ty) || option_inner_type(ty).is_some_and(is_string_type)
}

/// Whether the declared value type is syntactically `Option<T>`, returning the
/// inner `T`. Only a bare single-argument `Option` path qualifies; anything
/// else (including a type alias that happens to resolve to an `Option`) is
/// treated as scalar, since the generated test code keys off the written
/// type's capabilities, not its resolution.
fn option_inner_type(ty: &Type) -> Option<&Type> {
    let Type::Path(path) = ty else {
        return None;
    };
    if path.qself.is_some() {
        return None;
    }
    let segment = path.path.segments.last()?;
    if segment.ident != "Option" {
        return None;
    }
    let syn::PathArguments::AngleBracketed(arguments) = &segment.arguments else {
        return None;
    };
    if arguments.args.len() != 1 {
        return None;
    }
    match arguments.args.first()? {
        syn::GenericArgument::Type(inner) => Some(inner),
        _ => None,
    }
}

/// Whether the declared value type is syntactically `Vec<T>`, returning the
/// inner `T`. The same bare single-argument-path rule as
/// [`option_inner_type`] applies: the generated test code keys off the
/// written type, so a type alias that resolves to a `Vec` is treated as
/// scalar. For `Option<Vec<T>>` declarations, call this on the
/// [`option_inner_type`] result.
fn vec_inner_type(ty: &Type) -> Option<&Type> {
    let Type::Path(path) = ty else {
        return None;
    };
    if path.qself.is_some() {
        return None;
    }
    let segment = path.path.segments.last()?;
    if segment.ident != "Vec" {
        return None;
    }
    let syn::PathArguments::AngleBracketed(arguments) = &segment.arguments else {
        return None;
    };
    if arguments.args.len() != 1 {
        return None;
    }
    match arguments.args.first()? {
        syn::GenericArgument::Type(inner) => Some(inner),
        _ => None,
    }
}

/// The element type of a vector declaration: `Vec<T>` yields `T`, and
/// `Option<Vec<T>>` (the `Option` expressing resolved nullability) also
/// yields `T`. Scalar declarations yield `None`.
fn vector_element_type(ty: &Type) -> Option<&Type> {
    if let Some(inner) = vec_inner_type(ty) {
        return Some(inner);
    }
    option_inner_type(ty).and_then(vec_inner_type)
}

/// Which surface a generated sample binding compiles through: the CLI harness
/// parses a sample through the declared `enum_values` function (or the
/// delimiter-split vector grammar), while the YAML harness decodes a sample
/// through `serde_json` against the fragment field's inner type (the
/// two-stage capture decodes fragment fields from `serde_json::Value`, so
/// this is faithful).
#[derive(Clone, Copy, PartialEq, Eq)]
enum SampleSurface {
    Cli,
    Yaml,
}

/// The `let expected: <ty> = ...;` binding for one declared sample. Scalar
/// declarations parse the sample as the declared type; `Option<T>`
/// declarations parse as the inner `T` and wrap `Some` (`Option<T>` has no
/// `FromStr`). An `enum_values` declaration parses the CLI sample through the
/// named function and decodes the YAML sample through `serde_yaml` against
/// the inner type. A vector declaration collects `vec![sample.parse()?]`
/// (or splits on the declared `value_delimiter`) on the CLI surface and
/// decodes `serde_json::from_str::<Vec<T>>(sample)` on the YAML surface (so
/// YAML samples are written as JSON-compatible flow lists).
fn sample_expected_binding(
    option: &OptionDecl,
    sample: proc_macro2::TokenStream,
    parse_expect: &str,
    surface: SampleSurface,
) -> proc_macro2::TokenStream {
    // A `field = <type>` CLI override owns the CLI fragment field's shape, so
    // the CLI sample binds against the overridden type; the YAML surface
    // always binds against the declared type.
    let cli_override = match surface {
        SampleSurface::Cli => option.cli.as_ref().and_then(|cli| cli.field.as_ref()),
        SampleSurface::Yaml => None,
    };
    let ty = cli_override.unwrap_or(&option.ty);
    // A declared transform owns the stored form: the expected value is the
    // transformed authored sample. The CLI side keeps the parse identity;
    // the YAML side decodes the declared type from the sample's JSON
    // spelling (a string sample carries its own JSON quotes).
    if let Some(transform) = &option.transform {
        return match surface {
            SampleSurface::Cli => match option_inner_type(ty) {
                Some(inner) => quote! {
                    let expected: #ty = #transform(&::std::option::Option::Some(#sample.parse::<#inner>().expect(#parse_expect)));
                },
                None => quote! {
                    let expected: #ty = #transform(&#sample.parse::<#ty>().expect(#parse_expect));
                },
            },
            SampleSurface::Yaml => quote! {
                let expected: #ty =
                    #transform(&::serde_json::from_str::<#ty>(#sample).expect(#parse_expect));
            },
        };
    }
    // An enum value parser owns both surfaces' bindings: the CLI side parses
    // through it, the YAML side decodes the inner type from its actual scalar,
    // flow-list, or object spelling.
    if let Some(parser) = &option.enum_values {
        let inner = option_inner_type(ty).unwrap_or(ty);
        return match surface {
            SampleSurface::Cli => match option_inner_type(ty) {
                Some(_) => quote! {
                    let expected: #ty = ::std::option::Option::Some(#parser(#sample).expect(#parse_expect));
                },
                None => quote! {
                    let expected: #ty = #parser(#sample).expect(#parse_expect);
                },
            },
            SampleSurface::Yaml => match option_inner_type(ty) {
                Some(_) => quote! {
                    let expected: #ty = ::std::option::Option::Some(
                        ::serde_yaml::from_str::<#inner>(#sample).expect(#parse_expect),
                    );
                },
                None => quote! {
                    let expected: #ty =
                        ::serde_yaml::from_str::<#inner>(#sample).expect(#parse_expect);
                },
            },
        };
    }
    // A vector declaration collects parsed elements on the CLI surface (one
    // value, or the delimiter-split entries) and decodes a JSON flow list on
    // the YAML surface.
    if let Some(element) = vector_element_type(ty) {
        let is_option = option_inner_type(ty).is_some();
        let delimiter = option
            .cli
            .as_ref()
            .and_then(|cli| cli.value_delimiter.as_ref());
        let collect = match delimiter {
            Some(delimiter) => quote! {
                #sample
                    .split(#delimiter)
                    .map(|entry| entry.parse::<#element>().expect(#parse_expect))
                    .collect::<Vec<#element>>()
            },
            None => quote! {
                vec![#sample.parse::<#element>().expect(#parse_expect)]
            },
        };
        return match surface {
            SampleSurface::Cli if is_option => quote! {
                let expected: #ty = ::std::option::Option::Some(#collect);
            },
            SampleSurface::Cli => quote! {
                let expected: #ty = #collect;
            },
            SampleSurface::Yaml if is_option => quote! {
                let expected: #ty = ::std::option::Option::Some(
                    ::serde_json::from_str::<Vec<#element>>(#sample).expect(#parse_expect),
                );
            },
            SampleSurface::Yaml => quote! {
                let expected: #ty =
                    ::serde_json::from_str::<Vec<#element>>(#sample).expect(#parse_expect);
            },
        };
    }
    match option_inner_type(ty) {
        Some(inner) => quote! {
            let expected: #ty = ::std::option::Option::Some(#sample.parse::<#inner>().expect(#parse_expect));
        },
        None => quote! {
            let expected: #ty = #sample.parse().expect(#parse_expect);
        },
    }
}

/// The wire-value assertion against an expected expression. Scalar
/// declarations compare with `serde_json::Value == T` (serde_json implements
/// `PartialEq` for the scalar authored types); `Option<T>` declarations
/// compare through `serde_json::to_value` (`Option<T>` has no
/// `PartialEq<Value>`), so a `None` expectation asserts the wire null of an
/// absent or explicitly-null field. Enum and vector declarations likewise
/// compare through `serde_json::to_value` (a `Value == Enum`/`Value == Vec`
/// comparison does not exist). A RootNode-shape owner always compares through
/// `serde_json::to_value`: its omission materializes the resolved wire
/// default (possibly `null`, for a `resolve_optional` field) rather than a
/// declared-type scalar, so the expected value's type is the resolved wire
/// type, not the declared authored type.
fn wire_value_assertion(
    spec: &OwnerSpec,
    option: &OptionDecl,
    expected: proc_macro2::TokenStream,
    message: proc_macro2::TokenStream,
) -> proc_macro2::TokenStream {
    let ty = &option.ty;
    if matches!(&spec.overlay, OverlayShape::RootNode { .. })
        || option_inner_type(ty).is_some()
        || option.enum_values.is_some()
        || vector_element_type(ty).is_some()
    {
        quote! {
            assert_eq!(
                *wire(&document),
                ::serde_json::to_value(&#expected).expect("serialize the expected value"),
                #message
            );
        }
    } else {
        quote! {
            assert_eq!(*wire(&document), #expected, #message);
        }
    }
}

fn expand(
    block: CanonicalOptionsBlock,
    owner_path: &syn::Path,
    model_path: &syn::Path,
    env_error_path: &syn::Path,
) -> Result<proc_macro2::TokenStream> {
    let mut spec = owner_spec(&block.owner)?;
    if block.owner == "content_server" {
        let ty = &spec.resolved_ty;
        spec.resolved_ty = quote!(#model_path::#ty);
    }
    let owner_name = LitStr::new(&block.owner.to_string(), block.owner.span());
    let args_struct = format_ident!("{}", spec.args_struct);
    let yaml_struct = format_ident!("{}", spec.yaml_struct);
    let inventory = format_ident!("{}", spec.inventory);
    let env_bindings = format_ident!(
        "{}",
        spec.inventory.replace("CANONICAL_OPTIONS", "ENV_BINDINGS")
    );
    let sections_inventory = format_ident!(
        "{}_SECTIONS",
        spec.inventory
            .strip_suffix("_OPTIONS")
            .expect("owner inventory names end in `_OPTIONS`")
    );
    let converter_authored = format_ident!(
        "{}_CONVERTER_AUTHORED",
        spec.inventory
            .strip_suffix("_CANONICAL_OPTIONS")
            .expect("owner inventory names end in `_CANONICAL_OPTIONS`")
    );
    let apply_param = format_ident!("{}", spec.apply_param);
    let resolved_ty = &spec.resolved_ty;
    let descriptor = quote!(#owner_path::descriptor);

    let mut cli_fields = Vec::new();
    let mut cli_validate_segments = Vec::new();
    let mut cli_overlay_segments = Vec::new();
    // A fallible owner's constructors return `anyhow::Result<Vec<_>>`.
    let construct_try = block.fallible_overlays.then(|| quote!(?));
    let ops_enum = generated_ops_enum(&block.owner);
    let mut op_variants = Vec::new();
    let mut op_apply_arms = Vec::new();
    let mut op_wire_arms = Vec::new();
    // Fields whose generated field operation exists (from the CLI pass); the
    // YAML pass reuses it or generates it for a YAML-only leaf.
    let mut op_fields: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    let mut cli_fold_accessors = Vec::new();
    let mut yaml_entries: Vec<YamlEntry<'_>> = Vec::new();
    let mut descriptor_entries = Vec::new();
    let mut env_binding_entries = Vec::new();
    let mut test_modules = Vec::new();
    let mut converter_authored_entries: Vec<&LitStr> = Vec::new();

    // Pre-parse every YAML key so section membership is known before the
    // per-option CLI pass renames a section member's fragment field to
    // `<section>_<member>` (member idents collide across sections).
    let section_of_canonical = |canonical: &str| -> Option<(usize, &SectionDecl)> {
        block
            .sections
            .iter()
            .enumerate()
            .find(|(_, section)| canonical.starts_with(&format!("{}.", section.key.value())))
    };
    let pre_parsed_keys: Vec<Option<YamlKey>> = block
        .options
        .iter()
        .map(|option| {
            option
                .yaml
                .as_ref()
                .map(|yaml| yaml_key(&option.field, yaml, spec.yaml_struct))
                .transpose()
        })
        .collect::<Result<Vec<_>>>()?;
    let member_section_index: Vec<Option<usize>> = block
        .options
        .iter()
        .map(|option| {
            option
                .yaml
                .as_ref()
                .and_then(|yaml| section_of_canonical(&yaml.canonical.value()))
                .map(|(index, _)| index)
        })
        .collect();
    // A CLI-carrying section emits its valueless switch field at the
    // section's first member in declaration order, inserted immediately
    // before the first CLI-surfaced member's clap field (the flattened
    // `--help` order matches the hand-written field order), and emits one
    // any-presence overlay construction at that position covering every
    // member surface.
    let mut section_emitted: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();

    // Fold pairing: a `fold_into` secondary emits no overlay or apply
    // segment; the primary's segments fold both surfaces' authored bools
    // through the declared function. Map the primary's field name to the
    // secondary's declaration field ident, the secondary's CLI fragment
    // field ident, and the fold function. Parse time guarantees the
    // secondary carries a switch CLI surface.
    let mut fold_pairs: std::collections::BTreeMap<String, (Ident, Ident, ExprPath)> =
        std::collections::BTreeMap::new();
    for option in &block.options {
        if let Some((primary_ident, fold_fn)) = &option.fold_into {
            let secondary_cli_fragment = match &option.cli {
                Some(cli) => cli_field_ident(cli)?,
                None => {
                    return Err(syn::Error::new(
                        option.field.span(),
                        format!(
                            "canonical option `{}` declares `fold_into` without a CLI surface; the fold's CLI half adapts switch flags via `.then_some(true)`",
                            option.field
                        ),
                    ));
                }
            };
            fold_pairs.insert(
                primary_ident.to_string(),
                (
                    option.field.clone(),
                    secondary_cli_fragment,
                    fold_fn.clone(),
                ),
            );
        }
    }

    // Fold-constructor membership: a `cli_fold` member emits no overlay
    // segment; the primary's `construct` arm gates on any-presence across the
    // primary and every member. Map the primary's field name to each member's
    // CLI presence expression. Parse time guarantees the member carries a CLI
    // surface.
    let mut cli_fold_members: std::collections::BTreeMap<String, Vec<proc_macro2::TokenStream>> =
        std::collections::BTreeMap::new();
    for option in &block.options {
        let Some(primary_ident) = &option.cli_fold else {
            continue;
        };
        let Some(cli) = &option.cli else {
            return Err(syn::Error::new(
                option.field.span(),
                format!(
                    "canonical option `{}` declares `cli_fold` without a CLI surface; the fold constructor reads the member's CLI fragment field",
                    option.field
                ),
            ));
        };
        let fragment_field = cli_field_ident(cli)?;
        let presence = cli_presence_tokens(&fragment_field, cli, &option.ty);
        cli_fold_members
            .entry(primary_ident.to_string())
            .or_default()
            .push(presence);
    }

    for (option_index, option) in block.options.iter().enumerate() {
        let field = &option.field;
        converter_authored_entries.extend(option.converter_authors.iter());
        let field_name = LitStr::new(&field.to_string(), field.span());
        let ty = &option.ty;
        // Descriptor display names strip the spaces `quote!` inserts between
        // tokens, matching `path_literal` (authored value types are owned, so
        // no lifetime spacing can be lost).
        let ty_name = LitStr::new(&quote!(#ty).to_string().replace(' ', ""), field.span());
        let cfgs = &option.cfgs;
        let variant = variant_ident(field);
        let validate = &option.validate;
        let validate_name = path_literal(validate);
        // Section membership, when the option's dotted YAML key matches a
        // declared `section(...)` item. The member's CLI fragment field is
        // named `<section>_<member>` (member idents collide across sections).
        let member_section = member_section_index[option_index].map(|index| &block.sections[index]);
        let parsed_key = &pre_parsed_keys[option_index];
        // A fold-constructor primary's any-presence gate exists only in the
        // flat overlay arm; a section member emits no overlay segment of its
        // own, so the constructor would never run.
        if member_section.is_some_and(|section| section.union.is_some()) {
            let cli = option.cli.as_ref();
            for (key, present) in [
                ("negation", cli.is_some_and(|cli| cli.negation.is_some())),
                ("pack", cli.is_some_and(|cli| cli.pack.is_some())),
                ("transform", option.transform.is_some()),
                ("variant", cli.is_some_and(|cli| cli.variant.is_some())),
                ("label", cli.is_some_and(|cli| cli.label.is_some())),
                ("field", cli.is_some_and(|cli| cli.field.is_some())),
            ] {
                if present {
                    return Err(syn::Error::new(
                        field.span(),
                        format!(
                            "canonical option `{field}` declares `{key}` on a section member; the section fold does not consume this hook"
                        ),
                    ));
                }
            }
        }
        if let Some(cli) = &option.cli
            && cli.construct.is_some()
            && member_section.is_some()
        {
            return Err(syn::Error::new(
                option.field.span(),
                format!(
                    "canonical option `{field}` declares cli `construct` on a section member; the fold constructor's any-presence gate exists only in the flat overlay arm"
                ),
            ));
        }

        let cli_desc = match &option.cli {
            Some(cli) => {
                let long = &cli.long;
                let help = &cli.help;
                let fragment_field = match (member_section, parsed_key) {
                    (
                        Some(section),
                        Some(YamlKey {
                            leaf_ident,
                            section: Some((_, section_ident, _)),
                            ..
                        }),
                    ) => {
                        let _ = section;
                        format_ident!(
                            "{}_{}",
                            section_ident,
                            leaf_ident,
                            span = option.field.span()
                        )
                    }
                    _ => cli_field_ident(cli)?,
                };
                // The explicit `help` is the flag's user-facing text; doc
                // comments stay on the declaration and the YAML field so a
                // multi-paragraph internal note can never become `long_help`.
                // The fragment field's type and clap argument shape follow the
                // declared `shape`: `value` takes one value into `Option<T>`,
                // `optional_value` makes it optional with a bare flag
                // authoring `true`, and `switch` is a bare `bool` flag whose
                // presence authors `true`. Declared `visible_aliases` map to
                // the clap attribute verbatim on every shape.
                let visible_aliases = &cli.visible_aliases;
                let visible_aliases_attr = (!visible_aliases.is_empty())
                    .then(|| quote!(, visible_aliases = [#(#visible_aliases),*]));
                let allow_hyphen_attr = cli
                    .allow_hyphen_values
                    .is_some()
                    .then(|| quote!(, allow_hyphen_values = true));
                // A declared `short = 'm'` maps to the clap attribute
                // verbatim on the affirm field of every shape.
                let short_attr = cli.short.as_ref().map(|short| quote!(, short = #short));
                // A declared CLI parser emits verbatim; `enum_values` is the
                // declaration-level shorthand for the same conversion. A vector
                // parser yields the whole declared vector for YAML expectations,
                // while clap stores one element per raw token. Adapt that vector
                // to its sole element; `value_delimiter` still splits commas first.
                let value_parser_attr = cli
                    .value_parser
                    .as_ref()
                    .map(|parser| quote!(, value_parser = #parser))
                    .or_else(|| {
                        option.enum_values.as_ref().map(|parser| {
                            if let Some(element) = vector_element_type(ty) {
                                quote! {
                                    , value_parser = |raw: &str| -> ::std::result::Result<#element, ::std::string::String> {
                                        let values = #parser(raw).map_err(|error| error.to_string())?;
                                        let mut values = values.into_iter();
                                        let value = values.next().ok_or_else(|| {
                                            ::std::string::String::from("expected one parsed value")
                                        })?;
                                        if values.next().is_some() {
                                            return ::std::result::Result::Err(::std::string::String::from(
                                                "expected one parsed value per command-line token",
                                            ));
                                        }
                                        ::std::result::Result::Ok(value)
                                    }
                                }
                            } else {
                                quote!(, value_parser = #parser)
                            }
                        })
                    });
                // The vector-surface keys map to their clap attributes. The
                // `num_args` declaration is a range expression (e.g. `1..`),
                // parsed as a `syn::Expr` and re-emitted verbatim
                // (`num_args = 1..`); `value_delimiter = ','` stays a char
                // literal.
                let num_args_range_attr = cli
                    .num_args
                    .as_ref()
                    .map(|range| quote!(, num_args = #range));
                let value_delimiter_attr = cli
                    .value_delimiter
                    .as_ref()
                    .map(|delimiter| quote!(, value_delimiter = #delimiter));
                // The `heading` key maps to clap's `help_heading`, grouping
                // the flag (and its negation) under one help panel.
                let heading_attr = cli
                    .heading
                    .as_ref()
                    .map(|heading| quote!(, help_heading = #heading));
                // The negation pair: the affirm field conflicts with the
                // negation field by name, and the negation field (emitted
                // after the affirm field) conflicts back, reproducing the
                // hand-written mutual-conflict pair. The negation's help text
                // is derived from the affirm flag so it is never empty.
                let negation = cli.negation.as_ref();
                let neg_field = negation.map(cli_field_ident_for_long).transpose()?;
                let neg_field_name = neg_field
                    .as_ref()
                    .map(|ident| LitStr::new(&ident.to_string(), ident.span()));
                let affirm_conflict_attr = neg_field_name
                    .as_ref()
                    .map(|name| quote!(, conflicts_with = #name));
                let negation_field = match (negation, &neg_field, &neg_field_name) {
                    (Some(neg), Some(neg_field), Some(neg_field_name)) => {
                        let affirm_name =
                            LitStr::new(&fragment_field.to_string(), fragment_field.span());
                        let neg_help = cli.negation_help.clone().unwrap_or_else(|| {
                            LitStr::new(
                                &format!("Disable `--{}`", cli.long.value()),
                                cli.long.span(),
                            )
                        });
                        let _ = neg_field_name;
                        Some(quote! {
                            #(#cfgs)*
                            #[arg(long = #neg, help = #neg_help, conflicts_with = #affirm_name #heading_attr)]
                            pub #neg_field: bool,
                        })
                    }
                    _ => None,
                };
                let field_tokens = match cli.shape {
                    CliShape::Value => {
                        // An `Option<T>` declaration makes the fragment
                        // field `Option<Option<T>>`, which clap_derive maps
                        // to `num_args(0..=1)`: the bare flag would parse,
                        // author an explicit absent value, and silently
                        // override a YAML-authored one. Pin `num_args = 1`
                        // so a value flag always requires its value, the
                        // surface hand-wired `Option<T>` flags had. The pin
                        // does not fire on an `Option<Vec<T>>` declaration:
                        // its element-collecting surface already fixes one
                        // value per occurrence, and a declared `num_args`
                        // range overrides the pin.
                        let is_vec_option = option_inner_type(ty)
                            .is_some_and(|inner| vec_inner_type(inner).is_some());
                        let num_args_attr = (cli.field.is_none()
                            && option_inner_type(ty).is_some()
                            && !is_vec_option
                            && cli.num_args.is_none())
                        .then(|| quote!(, num_args = 1));
                        // A vector declaration is emitted verbatim as the
                        // fragment field type: `Vec<T>` collects every
                        // occurrence, `Option<Vec<T>>` collects into `Some`
                        // on the first occurrence and stays `None` when
                        // absent. Wrapping it in another `Option` (the scalar
                        // `Option<#ty>` form) would make the value type
                        // itself `Option<Vec<T>>`, which clap cannot parse.
                        // A declared `field = <type>` override is emitted
                        // verbatim and owns the surface's shape (the
                        // `num_args = 1` pin stays off; the declaration
                        // carries its own `num_args` when it needs one).
                        let field_ty = match &cli.field {
                            Some(override_ty) => quote!(#override_ty),
                            None if vector_element_type(ty).is_some() => quote!(#ty),
                            None => quote!(Option<#ty>), // clap_derive recognizes `Option<T>` only through the bare prelude spelling
                        };
                        quote! {
                            #(#cfgs)*
                            #[arg(long = #long, help = #help #heading_attr #short_attr #visible_aliases_attr #allow_hyphen_attr #value_parser_attr #num_args_attr #num_args_range_attr #value_delimiter_attr #affirm_conflict_attr)]
                            pub #fragment_field: #field_ty,
                            #negation_field
                        }
                    }
                    CliShape::OptionalValue => quote! {
                        #(#cfgs)*
                        #[arg(long = #long, help = #help #heading_attr #short_attr #visible_aliases_attr #allow_hyphen_attr #value_parser_attr, num_args = 0..=1, default_missing_value = "true" #affirm_conflict_attr)]
                        pub #fragment_field: Option<#ty>, // clap_derive recognizes `Option<T>` only through the bare prelude spelling
                        #negation_field
                    },
                    CliShape::Switch => {
                        // On an `Option<bool>` declaration the valueless
                        // switch surface stays a plain `bool` fragment field
                        // (see the shape restriction at parse time); the
                        // `Option` expresses the resolved field's
                        // nullability, not the CLI surface.
                        let field_ty = match option_inner_type(ty) {
                            Some(inner) => quote!(#inner),
                            None => quote!(#ty),
                        };
                        quote! {
                            #(#cfgs)*
                            #[arg(long = #long, help = #help #heading_attr #short_attr #visible_aliases_attr #affirm_conflict_attr)]
                            pub #fragment_field: #field_ty,
                            #negation_field
                        }
                    }
                };
                cli_fields.push(field_tokens);
                // A `detect` leaf on an authored-wrap owner whose CLI surface
                // has no hand-owned constructor gets the generated token
                // mapping: the exact token `auto` constructs provenance
                // `Auto` ahead of any pack/transform, and every other value
                // constructs the `Explicit` wrap. The declaration-time checks
                // (`validate_detect_policies`) restrict this to a plain
                // `String` fragment field, so `value` below is a `&String`
                // whose comparison with the token uses the standard
                // `PartialEq` blanket impls.
                let cli_generated_auto = matches!(option.auto, AutoPolicy::Detect(_))
                    && spec.cli_overlay_authored
                    && cli.construct.is_none()
                    && option.cli_fold.is_none();
                // A section member's clap field and CLI validator stay
                // per-member; only the overlay segment is suppressed (the
                // section's one any-presence construction, emitted after the
                // cli descriptor below, covers every member surface).
                if let Some(cli_validate) = &cli.validate {
                    // On a switch the only authored value is `true`; a
                    // declared CLI validator still runs, on that value, when
                    // the flag is set. A plain `Vec<T>` fragment field (a
                    // vector declaration or a `field = <type>` override) is
                    // always present, empty when the flag is absent, so the
                    // validator runs when the flag authored any value — the
                    // same authored-ness gate the overlay constructor uses.
                    let effective_ty = cli.field.as_ref().unwrap_or(ty);
                    let is_plain_vec = cli.shape == CliShape::Value
                        && vector_element_type(effective_ty).is_some()
                        && option_inner_type(effective_ty).is_none();
                    let segment = match cli.shape {
                        CliShape::Value if is_plain_vec => quote! {
                            #(#cfgs)*
                            if !self.#fragment_field.is_empty() {
                                #cli_validate(&self.#fragment_field)?;
                            }
                        },
                        // A generated-auto leaf skips the validator for the
                        // exact `auto` token: a provenance spelling is not a
                        // value and must not be fed to value validators.
                        CliShape::Value | CliShape::OptionalValue if cli_generated_auto => quote! {
                            #(#cfgs)*
                            if let ::std::option::Option::Some(value) = &self.#fragment_field {
                                if value != "auto" {
                                    #cli_validate(value)?;
                                }
                            }
                        },
                        CliShape::Value | CliShape::OptionalValue => quote! {
                            #(#cfgs)*
                            if let ::std::option::Option::Some(value) = &self.#fragment_field {
                                #cli_validate(value)?;
                            }
                        },
                        CliShape::Switch => quote! {
                            #(#cfgs)*
                            if self.#fragment_field {
                                #cli_validate(&self.#fragment_field)?;
                            }
                        },
                    };
                    cli_validate_segments.push(segment);
                }
                // A section member emits no overlay segment of its own.
                if member_section.is_none() {
                    // A declared CLI label rides the overlay variant's second
                    // payload (`concat!("--", #long)`); a declared transform owns
                    // the stored form, so the CLI overlay packs the transformed
                    // authored value (the validate segment already ran on the
                    // raw value). A declared `pack = fn` instead owns the CLI
                    // overlay payload conversion wholesale
                    // (`fn(<cli field type>) -> <payload type>` applied to the
                    // authored value's clone); no declaration combines `pack`
                    // with a YAML-store `transform`, and the pack wins on the
                    // CLI side. A declared `variant = <name>` overrides the
                    // derived overlay variant for every CLI construction below.
                    let label = cli.label.as_ref().map(|_| &cli.long);
                    let pack_value = match (&cli.pack, &option.transform) {
                        (Some(pack), _) => quote!(#pack(value.clone())),
                        (None, Some(transform)) => quote!(#transform(value)),
                        (None, None) => quote!(value.clone()),
                    };
                    // A `pack` on a switch surface receives the authored
                    // `true`: `fn(bool) -> <payload>` (e.g. a switch
                    // projecting an overlay enum variant).
                    let switch_payload = match &cli.pack {
                        Some(pack) => quote!(#pack(true)),
                        None => quote!(true),
                    };
                    // A CLI surface may opt out of the owner's authored-value
                    // wrap per option (`authored = false`): the overlay then
                    // carries the bare payload and the apply arm owns the
                    // provenance wrap.
                    let cli_authored = spec.cli_overlay_authored && cli.authored.is_none();
                    let cli_variant = cli.variant.as_ref().unwrap_or(&variant);
                    // A plain option of a generated-ops owner (stored at its
                    // wire field, no section nesting) constructs its
                    // generated field operation, wrapped in the hand enum's
                    // `Field` variant (see `generated_ops_enum`). A CLI
                    // `transform` runs while building the payload, so the
                    // store stays a plain assignment.
                    let op_owner = ops_enum.as_ref().filter(|_| {
                        cli.variant.is_none()
                            && cli.pack.is_none()
                            && cli.label.is_none()
                            && cli.construct.is_none()
                            && cli.field.is_none()
                            && option.cli_fold.is_none()
                            && option.fold_into.is_none()
                            && option.wire_derived.is_none()
                            && !cli_generated_auto
                            && parsed_key.as_ref().is_none_or(|key| key.section.is_none())
                    });
                    let plain_parts = op_owner.and_then(|_| {
                        plain_op(
                            owner_path,
                            &spec,
                            field,
                            cli_variant,
                            &option.ty,
                            cfgs,
                            cli_authored,
                            cli.shape == CliShape::Switch,
                        )
                    });
                    let plain_op = op_owner.filter(|_| plain_parts.is_some());
                    // A per-option-enum owner's operation rides its overlay
                    // enum's `Field` variant; a RootNode owner's rides the
                    // top-level variant named for the owner (`Benchmark`).
                    let field_variant = match (&spec.overlay, plain_op) {
                        (OverlayShape::RootNode { .. }, Some(ops)) => {
                            format_ident!("{}", ops.to_string().trim_end_matches("Op"))
                        }
                        _ => format_ident!("Field"),
                    };
                    let make_overlay = |payload: proc_macro2::TokenStream| match plain_op {
                        Some(ops) => overlay_construction(
                            &spec,
                            field,
                            &field_variant,
                            quote!(#ops::#cli_variant(#payload)),
                            None,
                        ),
                        None => overlay_construction(&spec, field, cli_variant, payload, label),
                    };
                    if let Some((variant_def, apply_arm, wire_arm)) = plain_parts {
                        op_variants.push(variant_def);
                        op_apply_arms.push(apply_arm);
                        op_wire_arms.push(wire_arm);
                        op_fields.insert(field.to_string());
                    }
                    let construction = match (cli.shape, cli_authored) {
                        (CliShape::Value | CliShape::OptionalValue, true) => {
                            // The generated-auto leaf's payload maps the exact
                            // token to provenance `Auto` ahead of the pack /
                            // transform, which therefore receives only
                            // non-`auto` values.
                            let payload = if cli_generated_auto {
                                quote! {
                                    if value == "auto" {
                                        #owner_path::value::AuthoredValue::Auto
                                    } else {
                                        #owner_path::value::AuthoredValue::Explicit(
                                            #pack_value
                                        )
                                    }
                                }
                            } else {
                                quote!(#owner_path::value::AuthoredValue::Explicit(
                                    #pack_value
                                ))
                            };
                            make_overlay(payload)
                        }
                        // The metrics owner's overlay variants carry plain
                        // payloads: `crate::config_env` constructs them directly.
                        (CliShape::Value | CliShape::OptionalValue, false) => {
                            make_overlay(pack_value.clone())
                        }
                        (CliShape::Switch, true) => {
                            make_overlay(quote!(#owner_path::value::AuthoredValue::Explicit(
                                #switch_payload
                            )))
                        }
                        (CliShape::Switch, false) => make_overlay(switch_payload),
                    };
                    // A negation-bearing declaration folds the affirm and negation
                    // fields through the generated `field()` accessor, which
                    // yields `Option<bool>`: `Some(true)` for the affirm,
                    // `Some(false)` for the negation, `None` when neither is set.
                    // The construction binds the folded value directly (a
                    // negation declaration's overlay payload is the resolved
                    // `bool`, not a fixed `true`).
                    let fold_construction = |value: proc_macro2::TokenStream| {
                        if cli_authored {
                            make_overlay(
                                quote!(#owner_path::value::AuthoredValue::Explicit(#value)),
                            )
                        } else {
                            make_overlay(value)
                        }
                    };
                    // Each pushed operation carries the flag that authored it
                    // (the negation flag when a negation pair resolves `false`).
                    let affirm_spelling =
                        LitStr::new(&format!("--{}", cli.long.value()), cli.long.span());
                    let picked_spelling = match negation {
                        Some(negation) => {
                            let negation_spelling =
                                LitStr::new(&format!("--{}", negation.value()), negation.span());
                            quote!(if value { #affirm_spelling } else { #negation_spelling })
                        }
                        None => quote!(#affirm_spelling),
                    };
                    let overlay_segment = if option.cli_fold.is_some() {
                        // A fold-constructor member emits no overlay segment:
                        // the primary's `construct` arm reads every member's
                        // fragment field.
                        None
                    } else if let Some(construct) = &cli.construct {
                        // The fold-constructor primary's overlay segment is
                        // the hand-written constructor, gated on any-presence
                        // of the primary plus every `cli_fold` member (the
                        // same shape-aware presence forms as the generated
                        // gates: a switch's flag, a plain vec's non-emptiness,
                        // a scalar's `Some`).
                        let mut presence_checks =
                            vec![cli_presence_tokens(&fragment_field, cli, ty)];
                        if let Some(members) = cli_fold_members.get(&field.to_string()) {
                            presence_checks.extend(members.iter().cloned());
                        }
                        Some(quote! {
                            #(#cfgs)*
                            if false #(|| #presence_checks)* {
                                overlays.extend(
                                    #construct(self)#construct_try
                                        .into_iter()
                                        .map(|overlay| (#affirm_spelling, overlay)),
                                );
                            }
                        })
                    } else if option.fold_into.is_some() {
                        // A fold secondary emits no overlay segment: the
                        // primary's fold arm carries both authored values.
                        None
                    } else if let Some((_secondary_field, secondary_cli_fragment, fold_fn)) =
                        fold_pairs.get(&field.to_string())
                    {
                        // The fold primary (a switch without negation, checked at
                        // parse time) folds the two switch flags through the
                        // declared function; `None` (neither flag authored)
                        // pushes nothing.
                        let construction = fold_construction(quote!(value));
                        Some(quote! {
                            #(#cfgs)*
                            if let ::std::option::Option::Some(value) = #fold_fn(
                                self.#fragment_field.then_some(true),
                                self.#secondary_cli_fragment.then_some(true),
                            ) {
                                overlays.push((#affirm_spelling, #construction));
                            }
                        })
                    } else {
                        Some(match (cli.shape, negation) {
                            (CliShape::Switch, Some(_)) => {
                                let construction = fold_construction(quote!(value));
                                quote! {
                                    #(#cfgs)*
                                    if let ::std::option::Option::Some(value) = self.#field() {
                                        overlays.push((#picked_spelling, #construction));
                                    }
                                }
                            }
                            (CliShape::OptionalValue, Some(_)) => {
                                let construction = fold_construction(pack_value.clone());
                                quote! {
                                    #(#cfgs)*
                                    if let ::std::option::Option::Some(value) = self.#field() {
                                        overlays.push((#picked_spelling, #construction));
                                    }
                                }
                            }
                            (CliShape::Value | CliShape::OptionalValue, None) => {
                                // A plain `Vec<T>` declaration emits a bare `Vec<T>`
                                // fragment field (always present, empty when the flag
                                // is absent), so the overlay gates on non-emptiness
                                // rather than `Some`. An absent value flag leaves the
                                // vec empty, and a declared `num_args = 1..` range
                                // guarantees a present flag authors at least one
                                // element, so `!is_empty()` is exactly "the flag was
                                // set" — the same surface as the scalar `Option`
                                // `if let Some` form below. A `field = <type>`
                                // override owns the fragment field's shape, so the
                                // check consults the overridden type.
                                let effective_ty = cli.field.as_ref().unwrap_or(ty);
                                let is_plain_vec = cli.shape == CliShape::Value
                                    && vector_element_type(effective_ty).is_some()
                                    && option_inner_type(effective_ty).is_none();
                                if is_plain_vec {
                                    quote! {
                                        #(#cfgs)*
                                        let value = &self.#fragment_field;
                                        if !value.is_empty() {
                                            overlays.push((#affirm_spelling, #construction));
                                        }
                                    }
                                } else {
                                    quote! {
                                        #(#cfgs)*
                                        if let ::std::option::Option::Some(value) = &self.#fragment_field {
                                            overlays.push((#affirm_spelling, #construction));
                                        }
                                    }
                                }
                            }
                            (CliShape::Switch, None) => quote! {
                                #(#cfgs)*
                                if self.#fragment_field {
                                    overlays.push((#affirm_spelling, #construction));
                                }
                            },
                            // `negation` on a `value` shape is rejected at parse time.
                            (CliShape::Value, Some(_)) => {
                                unreachable!("negation on a value shape is rejected at parse time")
                            }
                        })
                    };
                    if let Some(overlay_segment) = overlay_segment {
                        cli_overlay_segments.push(quote! {
                            if include(#affirm_spelling) {
                                #overlay_segment
                            }
                        });
                    }
                }
                // The fold accessor named after the declared field folds the
                // affirm and negation fields to `Option<bool>`: a `switch`
                // affirm is valueless (`then_some(true)`), an
                // `optional_value` affirm carries its own `Option<bool>`;
                // the negation authors `false` either way.
                if let Some(neg_field) = &neg_field {
                    let accessor = match cli.shape {
                        CliShape::Switch => quote! {
                            /// Fold the affirm and negation flags: `Some(true)`
                            /// for the affirm, `Some(false)` for the negation,
                            /// `None` when neither is authored.
                            pub fn #field(&self) -> ::std::option::Option<bool> {
                                self.#fragment_field
                                    .then_some(true)
                                    .or(self.#neg_field.then_some(false))
                            }
                        },
                        CliShape::OptionalValue => quote! {
                            /// Fold the affirm and negation flags: the affirm's
                            /// authored value, else `Some(false)` for the
                            /// negation, else `None`.
                            pub fn #field(&self) -> ::std::option::Option<bool> {
                                self.#fragment_field.or(self.#neg_field.then_some(false))
                            }
                        },
                        CliShape::Value => {
                            unreachable!("negation on a value shape is rejected at parse time")
                        }
                    };
                    cli_fold_accessors.push(quote! {
                        #(#cfgs)*
                        #accessor
                    });
                }
                let aliases = cli.visible_aliases.iter().chain(&cli.negation);
                let negation = match &cli.negation {
                    Some(long) => quote!(::std::option::Option::Some(#long)),
                    None => quote!(::std::option::Option::None),
                };
                let arg_constant = cli_fragment::arg_constant(&fragment_field);
                quote!(::std::option::Option::Some(#descriptor::CanonicalCliSurface { long: #long, negation: #negation, help: #help, aliases: &[#(#aliases),*], selector: ::std::option::Option::None, arg: #args_struct::#arg_constant }))
            }
            None => quote!(::std::option::Option::None),
        };

        // The section's switch field and its one any-presence overlay
        // construction land at the section's first member in declaration
        // order (the push order matches the hand-written fold's position).
        // The switch field itself lands immediately BEFORE the first
        // CLI-surfaced member's clap field — just pushed above when this
        // member carries the surface — so the flattened `--help` order
        // matches the hand-written field order; when the first member is
        // YAML-only the switch simply precedes every later member field. The
        // construction gates on the switch or any member flag, authors the
        // declared wire struct as a struct literal (CLI-surfaced members take
        // their authored `Option` values, YAML-only members fill `None`), and
        // pushes the owner's overlay variant named after the section; no
        // surface authored pushes nothing.
        if let Some(section) = member_section {
            let section_index = member_section_index[option_index].expect("matched");
            if let Some(switch_spelling) = &section.cli_switch
                && section_emitted.insert(section_index)
            {
                let switch_help = section.cli_switch_help.as_ref().expect("checked");
                let switch_heading_attr = section
                    .cli_switch_heading
                    .as_ref()
                    .map(|heading| quote!(, help_heading = #heading));
                let switch_field = cli_field_ident_for_long(switch_spelling)?;
                // Gate the switch with the same `#[cfg]`s as its members: with
                // every member compiled out, an ungated switch would parse and
                // do nothing.
                let switch_field_tokens = quote! {
                    #(#cfgs)*
                    #[arg(long = #switch_spelling, help = #switch_help #switch_heading_attr)]
                    pub #switch_field: bool,
                };
                if option.cli.is_some() {
                    let insert_at = cli_fields.len() - 1;
                    cli_fields.insert(insert_at, switch_field_tokens);
                } else {
                    cli_fields.push(switch_field_tokens);
                }
                let wire_path = section
                    .wire
                    .as_ref()
                    .expect("a CLI-carrying section declares `wire` (block validation)");
                let Some(YamlKey {
                    section: Some((_, section_ident, section_struct)),
                    ..
                }) = parsed_key
                else {
                    unreachable!("a section member's parsed key carries the section");
                };
                let mut presence_checks = vec![quote!(self.#switch_field)];
                let mut struct_fields = Vec::new();
                for (member_index, member) in block.options.iter().enumerate() {
                    if member_section_index[member_index] != Some(section_index) {
                        continue;
                    }
                    let Some(YamlKey {
                        leaf_ident: member_leaf_ident,
                        ..
                    }) = &pre_parsed_keys[member_index]
                    else {
                        unreachable!("a section member declares a dotted YAML key");
                    };
                    match &member.cli {
                        Some(member_cli) => {
                            let member_field = format_ident!(
                                "{}_{}",
                                section_ident,
                                member_leaf_ident,
                                span = member.field.span()
                            );
                            presence_checks.push(match member_cli.shape {
                                CliShape::Switch => quote!(self.#member_field),
                                _ => quote!(self.#member_field.is_some()),
                            });
                            struct_fields
                                .push(quote!(#member_leaf_ident: self.#member_field.clone()));
                        }
                        None => {
                            struct_fields
                                .push(quote!(#member_leaf_ident: ::std::option::Option::None));
                        }
                    }
                }
                let section_variant = variant_ident(section_ident);
                // A `bool_or` union's operation payload is optional: `None`
                // is an authored `false`. The CLI surface only enables.
                let construction = overlay_construction(
                    &spec,
                    section_ident,
                    &section_variant,
                    quote!(::std::option::Option::Some(#wire_path { #(#struct_fields,)* })),
                    None,
                );
                // The section switch names the combined operation.
                let section_spelling = LitStr::new(
                    &format!("--{}", switch_spelling.value()),
                    switch_spelling.span(),
                );
                cli_overlay_segments.push(quote! {
                    #(#cfgs)*
                    if include(#section_spelling) && (false #(|| #presence_checks)*) {
                        overlays.push((#section_spelling, #construction));
                    }
                });
                let _ = section_struct;
            }
        }

        let yaml_desc = match &option.yaml {
            Some(yaml) => {
                let canonical = &yaml.canonical;
                let aliases = &yaml.aliases;
                yaml_entries.push(YamlEntry {
                    option,
                    yaml,
                    key: parsed_key.clone().expect("matched on Some(yaml)"),
                });
                quote!(::std::option::Option::Some(#descriptor::CanonicalYamlSurface { canonical: #canonical, aliases: &[#(#aliases),*] }))
            }
            None => quote!(::std::option::Option::None),
        };

        let absence_desc = match &option.absence {
            AbsencePolicy::Required => quote!(#descriptor::CanonicalAbsencePolicy::Required),
            AbsencePolicy::Default(default) => {
                let name = path_literal(default);
                quote!(#descriptor::CanonicalAbsencePolicy::Default(#name))
            }
            AbsencePolicy::Grouped(policy) => {
                let name = path_literal(policy);
                quote!({ let _ = #policy; #descriptor::CanonicalAbsencePolicy::Grouped(#name) })
            }
        };
        let auto_desc = match &option.auto {
            AutoPolicy::Forbidden => quote!(#descriptor::CanonicalAutoPolicy::Forbidden),
            AutoPolicy::Detect(detector) => {
                quote!(#descriptor::CanonicalAutoPolicy::Detect(#detector))
            }
            AutoPolicy::Literal => quote!(#descriptor::CanonicalAutoPolicy::Literal),
        };
        let transform_desc = match &option.transform {
            Some(transform) => {
                let name = path_literal(transform);
                quote!(::std::option::Option::Some(#name))
            }
            None => quote!(::std::option::Option::None),
        };

        if let (Some(path), Some(_)) = (&option.path_override, &option.yaml) {
            return Err(syn::Error::new(
                path.span(),
                "`path` names the Config v2 location of a CLI-only option; a YAML option's path is its key",
            ));
        }
        let declared_path = option.path_override.clone().unwrap_or_else(|| {
            LitStr::new(
                &option_path(
                    spec.path_prefix,
                    option
                        .yaml
                        .as_ref()
                        .map(|yaml| yaml.canonical.value())
                        .as_deref(),
                    &option.field.to_string(),
                ),
                option.field.span(),
            )
        });
        // The direct wire store of a generated apply: `<wire_prefix below
        // run.cfg>.<field>` (or `.<section>.<leaf>` for a nested key), the
        // same location the generated wire tests assert.
        let wire_desc = if let Some(store) = &option.wire_store {
            quote!(::std::option::Option::Some(#store))
        } else {
            let wire_derived = option.wire_derived.is_some()
                || member_section.is_some_and(|section| section.apply_manual.is_some());
            match (
                spec.wire_prefix.strip_prefix(&["run", "cfg"][..]),
                parsed_key,
            ) {
                (Some(prefix), Some(key))
                    if !wire_derived
                        && option.transform.is_none()
                        && option.fold_into.is_none() =>
                {
                    let mut segments: Vec<String> =
                        prefix.iter().map(|segment| (*segment).to_owned()).collect();
                    match &key.section {
                        Some((_, section_ident, _)) => {
                            segments.push(section_ident.to_string());
                            segments.push(key.leaf_ident.to_string());
                        }
                        None => segments.push(field.to_string()),
                    }
                    let wire = LitStr::new(&segments.join("."), field.span());
                    quote!(::std::option::Option::Some(#wire))
                }
                _ => quote!(::std::option::Option::None),
            }
        };
        // An env-only plain option of a generated-ops owner gets its
        // generated field operation too: its env apply constructs it.
        if ops_enum.is_some()
            && option.cli.is_none()
            && option.env.is_some()
            && option.fold_into.is_none()
            && option.transform.is_none()
            && option.wire_derived.is_none()
            && let Some((variant_def, apply_arm, wire_arm)) = plain_op(
                owner_path,
                &spec,
                field,
                &variant_ident(field),
                &option.ty,
                cfgs,
                spec.cli_overlay_authored,
                false,
            )
        {
            op_variants.push(variant_def);
            op_apply_arms.push(apply_arm);
            op_wire_arms.push(wire_arm);
            op_fields.insert(field.to_string());
        }
        // The option's environment surface: a descriptor entry plus one
        // binding row (display path derived from the `OptionPath`).
        let env_desc = match &option.env {
            Some(env) => {
                let var = &env.var;
                let type_hint = &env.type_hint;
                let host_local = env.host_local;
                let apply = &env.apply;
                // The declaration-owned typed validator, adapted for the
                // value the handwritten `apply` parser produced: the common
                // env dispatch runs it after that parser has accepted the
                // value under the variable's own lexical grammar, so an env
                // value cannot bypass a declared constraint (`auto =
                // forbidden`, a finite range). The adapter converts the
                // parser's *normalized* authored value rather than
                // re-decoding the raw string, so a parser that trims,
                // clamps, or saturates its input keeps those semantics.
                // `EnvAuthoredDecode` is the compile-time forcing function
                // for new env options.
                let env_validate = quote! {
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
                };
                let display = env_display_path(&declared_path);
                env_binding_entries.push(quote! {
                    #(#cfgs)*
                    crate::config_env::ConfigEnvField {
                        path: #display,
                        option_path: ::std::option::Option::Some(#declared_path),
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
        let test_exclusions =
            generated_test_exclusions(&spec, &block.generated_tests, option, member_section);
        let provenance_exclusion = exclusion_tokens(test_exclusions.provenance.as_ref());
        let sweep_exclusion = exclusion_tokens(test_exclusions.sweep.as_ref());
        let omission_exclusion = exclusion_tokens(test_exclusions.omission.as_ref());
        let auto_exclusion = exclusion_tokens(test_exclusions.auto.as_ref());
        let routing_exclusion = exclusion_tokens(test_exclusions.routing.as_ref());
        descriptor_entries.push(quote! {
            #(#cfgs)*
            #descriptor::CanonicalOptionDescriptor {
                path: #declared_path,
                owner: #owner_name,
                field: #field_name,
                rust_type: #ty_name,
                cli: #cli_desc,
                cli_more: &[],
                yaml: #yaml_desc,
                env: #env_desc,
                absence: #absence_desc,
                validate: #validate_name,
                auto: #auto_desc,
                transform: #transform_desc,
                wire: #wire_desc,
                provenance_test_exclusion: #provenance_exclusion,
                sweep_test_exclusion: #sweep_exclusion,
                omission_test_exclusion: #omission_exclusion,
                auto_test_exclusion: #auto_exclusion,
                routing_test_exclusion: #routing_exclusion,
                surface: #descriptor::CanonicalSurface::Public,
            },
        });

        // A section member's sample bodies inject the section's required
        // siblings' first valid samples, so one member's sample compiles the
        // whole section (a required member decodes missing-field otherwise).
        // The pairs carry the sibling's leaf KEY spelling (the serde rename
        // surface), not its derived field ident.
        let mut required_sibling_samples: Vec<(LitStr, LitStr)> = Vec::new();
        if let Some(section) = member_section
            && section.apply_manual.is_some()
        {
            for (candidate_index, candidate) in block.options.iter().enumerate() {
                if member_section_index[candidate_index] != member_section_index[option_index]
                    || candidate_index == option_index
                    || !matches!(candidate.absence, AbsencePolicy::Required)
                {
                    continue;
                }
                let Some(key) = &pre_parsed_keys[candidate_index] else {
                    unreachable!("a required section member declares a YAML key");
                };
                let sample = candidate
                    .samples
                    .yaml_valid
                    .first()
                    .expect("yaml surfaces require yaml_valid");
                required_sibling_samples.push((key.leaf.clone(), sample.clone()));
            }
        }

        test_modules.push(expand_test_module(
            &spec,
            option,
            &test_exclusions,
            option.fold_into.as_ref().map(|(primary, _)| primary),
            member_section,
            &required_sibling_samples,
        )?);
    }

    // Each declared section emits its own descriptor entry (carrying the
    // section's YAML key/aliases and CLI switch surface, so the descriptor
    // inventory routes the bare section spellings in the two-stage capture
    // and the parity gates keep the switch's registry row) and joins the
    // per-owner sections static.
    let mut section_static_entries = Vec::new();
    for section in &block.sections {
        let section_ident = yaml_segment_ident(&section.key.value(), section.key.span())?;
        let section_field_name = LitStr::new(&section_ident.to_string(), section.key.span());
        let section_key = &section.key;
        let section_aliases = &section.aliases;
        // The section fragment struct ident derives exactly as a member
        // key's nested arm derives it (`yaml_key`).
        let owner_prefix = spec
            .yaml_struct
            .strip_suffix("Yaml")
            .unwrap_or(spec.yaml_struct);
        let key_value = section.key.value();
        let section_camel = {
            let mut chars = key_value.chars();
            match chars.next() {
                Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
                None => String::new(),
            }
        };
        let section_ty_name = LitStr::new(
            &format!("{owner_prefix}{section_camel}Yaml"),
            section.key.span(),
        );
        let section_cli_desc = match (&section.cli_switch, &section.cli_switch_help) {
            (Some(switch), Some(help)) => {
                let arg_constant = cli_fragment::arg_constant(&cli_field_ident_for_long(switch)?);
                quote!(::std::option::Option::Some(#descriptor::CanonicalCliSurface { long: #switch, negation: ::std::option::Option::None, help: #help, aliases: &[], selector: ::std::option::Option::None, arg: #args_struct::#arg_constant }))
            }
            _ => quote!(::std::option::Option::None),
        };
        // The container entry's absence names the section-level policy
        // record: a union section's unanimous member grouped fn (the
        // wire-struct default owner, unanimity enforced by validation), else
        // the section's own canonical key (omission resolves through the
        // members' per-leaf policies).
        let section_absence_desc = if section.union.is_some() {
            let unanimous = block
                .options
                .iter()
                .filter(|option| {
                    option.yaml.as_ref().is_some_and(|yaml| {
                        yaml.canonical
                            .value()
                            .starts_with(&format!("{}.", section.key.value()))
                    })
                })
                .find_map(|option| match &option.absence {
                    AbsencePolicy::Grouped(policy) => Some(path_literal(policy)),
                    _ => None,
                })
                .expect("validation pins unanimous grouped members on a union section");
            quote!(#descriptor::CanonicalAbsencePolicy::Grouped(#unanimous))
        } else {
            quote!(#descriptor::CanonicalAbsencePolicy::Grouped(#section_key))
        };
        let section_path = LitStr::new(
            &option_path(spec.path_prefix, Some(&section.key.value()), ""),
            section.key.span(),
        );
        descriptor_entries.push(quote! {
            #descriptor::CanonicalOptionDescriptor {
                path: #section_path,
                owner: #owner_name,
                field: #section_field_name,
                rust_type: #section_ty_name,
                cli: #section_cli_desc,
                cli_more: &[],
                yaml: ::std::option::Option::Some(#descriptor::CanonicalYamlSurface { canonical: #section_key, aliases: &[#(#section_aliases),*] }),
                env: ::std::option::Option::None,
                absence: #section_absence_desc,
                validate: "",
                auto: #descriptor::CanonicalAutoPolicy::Forbidden,
                transform: ::std::option::Option::None,
                wire: ::std::option::Option::None,
                provenance_test_exclusion: ::std::option::Option::Some("section members carry the per-option provenance tests"),
                sweep_test_exclusion: ::std::option::Option::Some("section members carry the per-option sweep tests"),
                omission_test_exclusion: ::std::option::Option::Some("section members carry the per-option omission tests"),
                auto_test_exclusion: ::std::option::Option::Some("section members carry the per-option auto tests"),
                routing_test_exclusion: ::std::option::Option::Some("section members carry their own routing proof or exclusion"),
                surface: #descriptor::CanonicalSurface::Public,
            },
        });
        section_static_entries.push(quote! {
            (#section_key, &[#(#section_aliases),*]),
        });
    }

    // Fail-closed collision checks for the generated YAML fragment idents,
    // across every declaration order. Flat options occupy their declared
    // field ident on the top-level fragment; a nested section occupies its
    // derived section ident, so the two namespaces must not collide, two
    // distinct section keys must not derive the same section ident, two
    // distinct leaf keys must not derive the same leaf ident within one
    // section, and a section key must not shadow a flat canonical key or
    // alias.
    {
        let mut flat_spellings = std::collections::BTreeSet::new();
        for entry in &yaml_entries {
            if entry.key.section.is_none() {
                flat_spellings.insert(entry.yaml.canonical.value());
                for alias in &entry.yaml.aliases {
                    flat_spellings.insert(alias.value());
                }
            }
        }
        // Top-fragment field ident -> what claimed it, and section ident ->
        // (section key, leaf ident -> leaf key), for diagnostics.
        let mut top_idents: std::collections::BTreeMap<String, String> =
            std::collections::BTreeMap::new();
        let mut sections: std::collections::BTreeMap<
            String,
            (String, std::collections::BTreeMap<String, String>),
        > = std::collections::BTreeMap::new();
        for entry in &yaml_entries {
            match &entry.key.section {
                None => {
                    let ident = entry.key.leaf_ident.to_string();
                    let claimant = format!("canonical option field `{}`", entry.option.field);
                    if let Some(existing) = top_idents.insert(ident, claimant) {
                        return Err(syn::Error::new(
                            entry.key.canonical.span(),
                            format!(
                                "canonical option field `{}` collides with {existing} on the generated YAML fragment",
                                entry.option.field
                            ),
                        ));
                    }
                }
                Some((section_key, section_ident, _)) => {
                    let key_string = section_key.value();
                    if flat_spellings.contains(&key_string) {
                        return Err(syn::Error::new(
                            section_key.span(),
                            format!(
                                "canonical YAML section key `{key_string}` shadows a flat canonical key or alias in the same owner block"
                            ),
                        ));
                    }
                    let ident_string = section_ident.to_string();
                    let claimant = format!("the section key `{key_string}`");
                    match top_idents.entry(ident_string.clone()) {
                        std::collections::btree_map::Entry::Vacant(slot) => {
                            slot.insert(claimant);
                        }
                        std::collections::btree_map::Entry::Occupied(existing) => {
                            // The same section key recurs for each of its
                            // leaves and legitimately re-claims its one field.
                            if existing.get() != &claimant {
                                return Err(syn::Error::new(
                                    section_key.span(),
                                    format!(
                                        "canonical YAML section key `{key_string}` derives fragment field `{ident_string}`, which collides with {}",
                                        existing.get()
                                    ),
                                ));
                            }
                        }
                    }
                    let (_, leaves) = sections
                        .entry(ident_string.clone())
                        .or_insert_with(|| (key_string.clone(), std::collections::BTreeMap::new()));
                    // A different section key deriving the same ident is
                    // rejected by the `top_idents` check above: its claimant
                    // string differs, so only one key reaches this map.
                    let leaf_ident_string = entry.key.leaf_ident.to_string();
                    if let Some(existing_leaf) =
                        leaves.insert(leaf_ident_string.clone(), entry.key.leaf.value())
                    {
                        return Err(syn::Error::new(
                            entry.key.leaf.span(),
                            format!(
                                "canonical YAML keys `{existing_leaf}` and `{}` derive the same section leaf field `{leaf_ident_string}`",
                                entry.key.leaf.value()
                            ),
                        ));
                    }
                }
            }
        }
    }

    let decode_surface_derive = block.decode_surface.as_ref().map(|registry| {
        quote! {
            #[derive(::aiperf_macros::ConfigDecodeKeys)]
            #[config_decode_keys(owner = #registry)]
        }
    });

    // The block-level `group(...)` declaration adds its policy methods to
    // the args fragment's impl block and its pinned policy tests as a
    // sibling module after the per-option ones.
    let group_methods = expand_group_methods(&block)?;
    if let Some(module) = expand_group_policy_module(&spec, &block)? {
        test_modules.push(module);
    }

    // Emit the YAML fragment fields and apply segments: flat options in
    // declaration order, with each nested section's one field, fragment
    // struct, and grouped apply emitted at its first leaf's position.
    let mut yaml_fields = Vec::new();
    let mut yaml_apply_segments = Vec::new();
    let mut nested_fragments = Vec::new();
    let mut emitted_sections: Vec<Ident> = Vec::new();
    for entry in &yaml_entries {
        let option = entry.option;
        let docs = &option.docs;
        let cfgs = &option.cfgs;
        let field = &option.field;
        let ty = &option.ty;
        let validate = &option.validate;
        let yaml = entry.yaml;
        match &entry.key.section {
            None => {
                let canonical = &yaml.canonical;
                let aliases = &yaml.aliases;
                // A `deserialize_with` function decodes the fragment field
                // itself (e.g. the accuracy one-or-many scalar-or-list split);
                // the field stays `Option<#ty>` and the function returns it.
                let deserialize_with_attr = yaml.deserialize_with.as_ref().map(|func| {
                    let path = path_literal(func);
                    quote!(, deserialize_with = #path)
                });
                yaml_fields.push(quote! {
                    #(#docs)*
                    #(#cfgs)*
                    #[serde(default, rename = #canonical #(, alias = #aliases)* #deserialize_with_attr)]
                    pub #field: ::std::option::Option<#ty>,
                });
                // The root owner's resolved fields carry per-field provenance
                // (`AuthoredValue<Option<T>>` on `PartialCanonicalRun`); the
                // endpoint and metrics owners' are plain values assigned
                // directly. A RootNode-shape owner's resolved field is a
                // `RootNode<T>` config/CLI replacement-root pair, so the
                // authored value is assigned into the field's `config` slot
                // and resolves under a CLI-authored `cli` slot at materialize
                // time. A declared transform owns the stored form, applied
                // after the raw authored value passes validation.
                let stored_value = match &option.transform {
                    Some(transform) => quote!(#transform(value)),
                    None => quote!(value.clone()),
                };
                let yaml_apply = if matches!(&spec.overlay, OverlayShape::RootNode { .. }) {
                    quote!(#apply_param.#field.config = ::std::option::Option::Some(#stored_value))
                } else {
                    let yaml_assignment = if spec.yaml_apply_authored {
                        quote!(#owner_path::value::AuthoredValue::Explicit(
                            #stored_value
                        ))
                    } else {
                        quote!(#stored_value)
                    };
                    quote!(#apply_param.#field = #yaml_assignment)
                };
                if yaml.apply_manual.is_some() {
                    // An `apply = manual` leaf's YAML half is hand-written
                    // (an operation leaf's derived mutation, or a
                    // cross-section fold consumed by merge machinery): the
                    // generated apply validates the authored value only, and
                    // the hand consumption reads the fragment field.
                    yaml_apply_segments.push(quote! {
                        #(#cfgs)*
                        if let ::std::option::Option::Some(value) = &self.#field {
                            #validate(value)?;
                        }
                    });
                } else if let Some((secondary_field, _cli_fragment, fold_fn)) =
                    fold_pairs.get(&field.to_string())
                {
                    // The fold primary's YAML apply folds both fragment
                    // fields through the declared function; `None` (neither
                    // key authored) stores nothing.
                    yaml_apply_segments.push(quote! {
                        #(#cfgs)*
                        if let ::std::option::Option::Some(value) = #fold_fn(self.#field, self.#secondary_field) {
                            #validate(&value)?;
                            #yaml_apply;
                        }
                    });
                } else if option.fold_into.is_some() {
                    // A fold secondary emits no apply segment: the primary's
                    // fold arm carries both authored values.
                } else if let Some(segment) = yaml_operation_segment(
                    owner_path,
                    &spec,
                    &block.owner,
                    ops_enum.as_ref(),
                    option,
                    canonical,
                    &stored_value,
                    &mut op_fields,
                    &mut op_variants,
                    &mut op_apply_arms,
                    &mut op_wire_arms,
                ) {
                    yaml_apply_segments.push(segment);
                } else {
                    yaml_apply_segments.push(quote! {
                        #(#cfgs)*
                        if let ::std::option::Option::Some(value) = &self.#field {
                            #validate(value)?;
                            #yaml_apply;
                        }
                    });
                }
            }
            Some((section_key, section_ident, struct_ident)) => {
                // A nested key matching a declared `section(...)` item takes
                // the item's emission (union wrapper, manual apply, fold
                // defaults); an unmatched key keeps the flat subsection
                // shape. A bare dotted key on a RootNode-shape owner still
                // has no honest emission; the item lifts the rejection for
                // its declared (non-union) sections only.
                let declared_section = block
                    .sections
                    .iter()
                    .find(|section| section.key.value() == section_key.value());
                if declared_section.is_none()
                    && matches!(&spec.overlay, OverlayShape::RootNode { .. })
                {
                    // A RootNode-shape owner's resolved fields are config/CLI
                    // replacement-root pairs, not `Option` sections: a nested
                    // section without a `section(...)` item has no honest
                    // emission (the grouped apply's section materialization
                    // does not exist on `RootNode<T>`).
                    return Err(syn::Error::new(
                        section_key.span(),
                        format!(
                            "canonical option `{field}` declares a nested YAML section on a RootNode-shape owner without a matching `section(...)` item; a RootNode resolved field is a config/CLI replacement-root pair, not an `Option` section, so there is no honest section emission"
                        ),
                    ));
                }
                if emitted_sections.iter().any(|seen| seen == section_ident) {
                    continue;
                }
                emitted_sections.push(section_ident.clone());
                let leaves: Vec<&YamlEntry> = yaml_entries
                    .iter()
                    .filter(|candidate| {
                        matches!(&candidate.key.section, Some((_, ident, _)) if ident == section_ident)
                    })
                    .collect();
                // One section's leaves must carry identical `#[cfg]` gates:
                // the section field and fragment struct can only be gated as
                // a whole, so a mixed-gate section has no honest emission.
                let section_cfgs = &leaves[0].option.cfgs;
                let section_cfg_tokens = section_cfgs
                    .iter()
                    .map(|cfg| quote!(#cfg).to_string())
                    .collect::<Vec<_>>();
                for leaf in &leaves {
                    let leaf_cfg_tokens = leaf
                        .option
                        .cfgs
                        .iter()
                        .map(|cfg| quote!(#cfg).to_string())
                        .collect::<Vec<_>>();
                    if leaf_cfg_tokens != section_cfg_tokens {
                        return Err(syn::Error::new(
                            leaf.option.field.span(),
                            format!(
                                "all leaves of one nested YAML section must carry identical `#[cfg]` gates; `{}` differs from `{}`",
                                leaf.option.field, leaves[0].option.field
                            ),
                        ));
                    }
                }
                // A `section(...)` item's `aliases` join the section field's
                // serde surface; the flat subsection shape's derived key
                // carries only its generated case counterpart.
                let section_aliases: Vec<LitStr> = match declared_section {
                    Some(section) => section.aliases.clone(),
                    None => with_case_counterpart(section_key, Vec::new()),
                };
                // `absence = required` members of a declared section (manual
                // sections only, per the block validation) emit without the
                // `Option` wrap and without `#[serde(default)]`, so serde's
                // own missing-field rejection fires at decode. A flat
                // subsection's required leaf keeps the hand-written `Option`
                // wrap: its required-ness is enforced by the owner's
                // hand-written finalizer, not by the decoder.
                let leaf_fields = leaves.iter().map(|leaf| {
                    let leaf_yaml = leaf.yaml;
                    let leaf_key = &leaf.key.leaf;
                    let leaf_aliases = &leaf_yaml.aliases;
                    let leaf_docs = &leaf.option.docs;
                    let leaf_cfgs = &leaf.option.cfgs;
                    let leaf_ident = &leaf.key.leaf_ident;
                    let leaf_ty = &leaf.option.ty;
                    // A section leaf's `deserialize_with` decodes the leaf
                    // field itself, exactly as a top-level leaf's does: the
                    // `Option`-wrapped member keeps `Option<#leaf_ty>` and the
                    // function returns it, while a `required` member keeps
                    // `#leaf_ty` and the function returns that.
                    let leaf_deserialize_with_attr =
                        leaf_yaml.deserialize_with.as_ref().map(|func| {
                            let path = path_literal(func);
                            quote!(, deserialize_with = #path)
                        });
                    if declared_section.is_some()
                        && matches!(leaf.option.absence, AbsencePolicy::Required)
                    {
                        quote! {
                            #(#leaf_docs)*
                            #(#leaf_cfgs)*
                            #[serde(rename = #leaf_key #(, alias = #leaf_aliases)* #leaf_deserialize_with_attr)]
                            pub #leaf_ident: #leaf_ty,
                        }
                    } else {
                        quote! {
                            #(#leaf_docs)*
                            #(#leaf_cfgs)*
                            #[serde(default, rename = #leaf_key #(, alias = #leaf_aliases)* #leaf_deserialize_with_attr)]
                            pub #leaf_ident: ::std::option::Option<#leaf_ty>,
                        }
                    }
                });
                // The fold-default accessors on a manual section: the hand
                // fold reads `<member>_or_default()` so the default cannot
                // drift from the declaration. The member field stays
                // `Option<#leaf_ty>` (only `required` members drop the
                // Option wrap), so the accessor folds authored-or-default.
                let fold_default_accessors =
                    if declared_section.is_some_and(|section| section.apply_manual.is_some()) {
                        leaves
                            .iter()
                            .filter_map(|leaf| match &leaf.option.absence {
                                AbsencePolicy::Default(default_fn) => {
                                    let leaf_ident = &leaf.key.leaf_ident;
                                    let leaf_ty = &leaf.option.ty;
                                    let accessor = format_ident!("{}_or_default", leaf_ident);
                                    Some(quote! {
                                        /// The member's authored value, or its declared
                                        /// canonical default when unauthored.
                                        pub fn #accessor(&self) -> #leaf_ty {
                                            self.#leaf_ident.clone().unwrap_or_else(#default_fn)
                                        }
                                    })
                                }
                                _ => None,
                            })
                            .collect::<Vec<_>>()
                    } else {
                        Vec::new()
                    };
                nested_fragments.push(quote! {
                    /// Generated closed Config-v2 decoder fragment for one
                    /// nested section of the owner's canonical options.
                    #(#cfgs)*
                    #[derive(Clone, Debug, Default, ::serde::Deserialize)]
                    #decode_surface_derive
                    #[serde(deny_unknown_fields)]
                    pub struct #struct_ident {
                        #(#leaf_fields)*
                    }

                    #(#cfgs)*
                    impl #struct_ident {
                        #(#fold_default_accessors)*
                    }
                });
                let section_field_ty = match declared_section {
                    Some(section) if section.union.is_some() => {
                        quote!(crate::config_shapes::ConfigBoolOr<#struct_ident>)
                    }
                    _ => quote!(#struct_ident),
                };
                yaml_fields.push(quote! {
                    #(#cfgs)*
                    #[serde(default, rename = #section_key #(, alias = #section_aliases)*)]
                    pub #section_ident: ::std::option::Option<#section_field_ty>,
                });
                for leaf in &leaves {
                    // A nested leaf's apply rides the section's grouped
                    // apply; a hand-written (`apply = manual`) or folding
                    // (`fold_into`) leaf reads flat fragment fields and has
                    // no honest nested emission.
                    if leaf.yaml.apply_manual.is_some() {
                        return Err(syn::Error::new(
                            leaf.option.field.span(),
                            format!(
                                "canonical option `{}` declares yaml `apply = manual` on a nested leaf; a hand-written apply reads the flat fragment field, and the nested section's grouped apply has no manual slot",
                                leaf.option.field
                            ),
                        ));
                    }
                    if leaf.option.fold_into.is_some() {
                        return Err(syn::Error::new(
                            leaf.option.field.span(),
                            format!(
                                "canonical option `{}` declares `fold_into` on a nested leaf; the fold's apply segment is emitted on the flat arm only",
                                leaf.option.field
                            ),
                        ));
                    }
                }
                // One member's apply segment. `apply` is `&mut #resolved_ty`
                // in the outer scope; the union arm shadows it with the
                // materialized section reference so the body is shared. A
                // fold-default member on a generated-apply section assigns
                // the declared default unconditionally when the section is
                // present (which also repairs a wire struct whose derived
                // `Default` lacks the authoring default).
                let leaf_apply_segments = |apply: proc_macro2::TokenStream| {
                    leaves
                        .iter()
                        .map(|leaf| {
                            let leaf_cfgs = &leaf.option.cfgs;
                            let leaf_ident = &leaf.key.leaf_ident;
                            let leaf_validate = &leaf.option.validate;
                            let leaf_stored = match &leaf.option.transform {
                                Some(transform) => quote!(#transform(value)),
                                None => quote!(value.clone()),
                            };
                            let yaml_assignment = if spec.yaml_apply_authored {
                                quote!(#owner_path::value::AuthoredValue::Explicit(
                                    #leaf_stored
                                ))
                            } else {
                                quote!(#leaf_stored)
                            };
                            // The bare-member convention belongs to union
                            // sections alone (`timeout_seconds: f64` declared
                            // for a wire `Option<f64>` member): the apply
                            // Some-wraps the store. Everywhere else the
                            // declaration type matches the wire field type
                            // exactly (the flat subsection's bare `enabled:
                            // bool` onto a bare wire `bool`), and an
                            // `Option<T>` member keeps the flat-subsection
                            // direct assignment either way.
                            let bare_union_member = declared_section
                                .is_some_and(|section| section.union.is_some())
                                && option_inner_type(&leaf.option.ty).is_none();
                            match &leaf.option.absence {
                                AbsencePolicy::Grouped(_) if bare_union_member => quote! {
                                    #(#leaf_cfgs)*
                                    if let ::std::option::Option::Some(value) = &section.#leaf_ident {
                                        #leaf_validate(value)?;
                                        #apply.#leaf_ident = ::std::option::Option::Some(#leaf_stored);
                                    }
                                },
                                AbsencePolicy::Grouped(_) => quote! {
                                    #(#leaf_cfgs)*
                                    if let ::std::option::Option::Some(value) = &section.#leaf_ident {
                                        #leaf_validate(value)?;
                                        #apply.#leaf_ident = #yaml_assignment;
                                    }
                                },
                                AbsencePolicy::Default(default_fn) if declared_section.is_some() => quote! {
                                    #(#leaf_cfgs)*
                                    {
                                        let value = section.#leaf_ident.clone().unwrap_or_else(#default_fn);
                                        #leaf_validate(&value)?;
                                        #apply.#leaf_ident = value;
                                    }
                                },
                                AbsencePolicy::Required if declared_section.is_some() => quote! {
                                    #(#leaf_cfgs)*
                                    #apply.#leaf_ident = section.#leaf_ident.clone();
                                },
                                // A flat subsection (no declared `section(...)`
                                // item) keeps the single hand-written segment
                                // for its required/default leaves: the field
                                // stays optional at decode, an authored value
                                // validates and stores, and required-ness or
                                // defaulting remains the owner module's
                                // hand-written finalizer's business.
                                AbsencePolicy::Default(_) | AbsencePolicy::Required => quote! {
                                    #(#leaf_cfgs)*
                                    if let ::std::option::Option::Some(value) = &section.#leaf_ident {
                                        #leaf_validate(value)?;
                                        #apply.#leaf_ident = #yaml_assignment;
                                    }
                                },
                            }
                        })
                        .collect::<Vec<_>>()
                };
                yaml_apply_segments.push(match declared_section {
                    Some(section) if section.union.is_some() => {
                        // A bool-or section's apply: absent stores nothing
                        // (guard-style, like every generated apply: the hand
                        // fold's `None => None` assignment is observable only
                        // against an earlier surface's store, which the
                        // overlay ordering already resolves), `Flag(false)`
                        // stores `None` (clearing a struct an earlier surface
                        // authored), `Flag(true)` materializes the section
                        // default, and `Config` materializes the section
                        // default and runs each member's apply.
                        let leaf_applies = leaf_apply_segments(quote!(resolved));
                        quote! {
                            #(#cfgs)*
                            match &self.#section_ident {
                                ::std::option::Option::None => {}
                                ::std::option::Option::Some(crate::config_shapes::ConfigBoolOr::Flag(false)) => {
                                    #apply_param.#section_ident = ::std::option::Option::None;
                                }
                                ::std::option::Option::Some(crate::config_shapes::ConfigBoolOr::Flag(true)) => {
                                    #apply_param.#section_ident =
                                        ::std::option::Option::Some(::std::default::Default::default());
                                }
                                ::std::option::Option::Some(crate::config_shapes::ConfigBoolOr::Config(section)) => {
                                    let resolved = #apply_param.#section_ident
                                        .get_or_insert_with(::std::default::Default::default);
                                    #(#leaf_applies)*
                                }
                            }
                        }
                    }
                    Some(section) if section.apply_manual.is_some() => {
                        // Hand consumption reads the section struct at its
                        // consumption point; the generated apply validates
                        // each authored member only.
                        let member_validations = leaves.iter().map(|leaf| {
                            let leaf_cfgs = &leaf.option.cfgs;
                            let leaf_ident = &leaf.key.leaf_ident;
                            let leaf_validate = &leaf.option.validate;
                            if matches!(leaf.option.absence, AbsencePolicy::Required) {
                                quote! {
                                    #(#leaf_cfgs)*
                                    #leaf_validate(&section.#leaf_ident)?;
                                }
                            } else {
                                quote! {
                                    #(#leaf_cfgs)*
                                    if let ::std::option::Option::Some(value) = &section.#leaf_ident {
                                        #leaf_validate(value)?;
                                    }
                                }
                            }
                        });
                        quote! {
                            #(#cfgs)*
                            if let ::std::option::Option::Some(section) = &self.#section_ident {
                                #(#member_validations)*
                            }
                        }
                    }
                    Some(section) if matches!(&spec.overlay, OverlayShape::RootNode { .. }) => {
                        // A present section authors its resolved config slot,
                        // including the section defaults for an empty mapping.
                        // Emitting owners enqueue that same value instead of
                        // mutating the base before the operation stack runs.
                        let leaf_applies = leaf_apply_segments(quote!(resolved));
                        if yaml_emits_operations(&block.owner) {
                            let variant = variant_ident(section_ident);
                            let key = LitStr::new(
                                &format!("{}.{}", spec.path_prefix, section.key.value()),
                                section.key.span(),
                            );
                            quote! {
                                #(#cfgs)*
                                if let ::std::option::Option::Some(section) = &self.#section_ident {
                                    let mut value = #apply_param.#section_ident.config.clone()
                                        .unwrap_or_default();
                                    {
                                        let resolved = &mut value;
                                        #(#leaf_applies)*
                                    }
                                    operations.push((#key, crate::canonical_plan::CanonicalOverlay::Document(
                                        crate::canonical_plan::DocumentSection::#variant(value),
                                    )));
                                }
                            }
                        } else {
                            quote! {
                                #(#cfgs)*
                                if let ::std::option::Option::Some(section) = &self.#section_ident {
                                    let resolved = #apply_param.#section_ident.config
                                        .get_or_insert_with(::std::default::Default::default);
                                    #(#leaf_applies)*
                                }
                            }
                        }
                    }
                    _ => {
                        let leaf_applies = leaf_apply_segments(quote!(resolved));
                        quote! {
                            #(#cfgs)*
                            if let ::std::option::Option::Some(section) = &self.#section_ident {
                                // A present section materializes its resolved
                                // default even when every leaf is omitted
                                // (`steadyState: {}` authors the section
                                // default), matching the hand-written decoders
                                // this replaces.
                                let resolved =
                                    #apply_param.#section_ident.get_or_insert_with(::std::default::Default::default);
                                #(#leaf_applies)*
                            }
                        }
                    }
                });
            }
        }
    }

    let overlays_fn = (!matches!(spec.overlay, OverlayShape::None)).then(|| {
        if block.fallible_overlays {
            quote! {
                /// CLI-authored typed overlays in declaration order, each with
                /// the flag that authored it. Absent flags enqueue nothing;
                /// `Absent` is not a default. A constructor's parsing failure
                /// stops the fold.
                pub fn overlays(
                    &self,
                ) -> ::anyhow::Result<::std::vec::Vec<(&'static str, crate::canonical_plan::CanonicalOverlay)>> {
                    self.overlays_for(|_| true)
                }

                /// Decode only selected declarations, identified by their
                /// affirmative flag (or the primary of a constructor/fold).
                /// Excluded constructors are never evaluated.
                pub fn overlays_for(
                    &self,
                    include: impl ::std::ops::Fn(&str) -> bool,
                ) -> ::anyhow::Result<::std::vec::Vec<(&'static str, crate::canonical_plan::CanonicalOverlay)>> {
                    let mut overlays = ::std::vec::Vec::new();
                    #(#cli_overlay_segments)*
                    ::std::result::Result::Ok(overlays)
                }
            }
        } else {
            quote! {
                /// CLI-authored typed overlays in declaration order, each with
                /// the flag that authored it. Absent flags enqueue nothing;
                /// `Absent` is not a default.
                pub fn overlays(
                    &self,
                ) -> ::std::vec::Vec<(&'static str, crate::canonical_plan::CanonicalOverlay)> {
                    self.overlays_for(|_| true)
                }

                /// Decode only selected declarations, identified by their
                /// affirmative flag (or the primary of a constructor/fold).
                /// Excluded constructors are never evaluated.
                pub fn overlays_for(
                    &self,
                    include: impl ::std::ops::Fn(&str) -> bool,
                ) -> ::std::vec::Vec<(&'static str, crate::canonical_plan::CanonicalOverlay)> {
                    let mut overlays = ::std::vec::Vec::new();
                    #(#cli_overlay_segments)*
                    overlays
                }
            }
        }
    });
    // The fragment's command description reproduces the doc comment the
    // derived fragment carried (rendered nowhere: every command that mounts
    // a scalar owner's fragment declares its own description).
    let fragment_about = LitStr::new(
        "Generated Clap fragment for this owner's canonical options.",
        proc_macro2::Span::call_site(),
    );
    let fragment = if cli_fields.is_empty() {
        proc_macro2::TokenStream::new()
    } else {
        cli_fragment::emit(
            owner_path,
            &args_struct,
            cli_fragment::CommandSettings {
                about: Some(&fragment_about),
                after_help: None,
            },
            cli_fields.iter().cloned(),
        )?
    };
    let args_fragment = (!cli_fields.is_empty()).then(|| {
        quote! {
            #fragment

            impl #args_struct {
                /// Run each CLI-authored value through its declared CLI
                /// validator, in declaration order.
                pub fn validate(&self) -> ::anyhow::Result<()> {
                    #(#cli_validate_segments)*
                    ::std::result::Result::Ok(())
                }

                #(#cli_fold_accessors)*

                #group_methods

                #overlays_fn
            }
        }
    });

    // An owner with generated field operations returns its YAML layer's
    // operations from `apply`; the others store every leaf onto the base.
    let yaml_apply_fn = if ops_enum.is_some() || yaml_emits_operations(&block.owner) {
        quote! {
            /// Validate each YAML-authored value with its declared
            /// canonical validator, in declaration order: a leaf of an
            /// owner that emits operations becomes a YAML-layer field
            /// operation (returned with its authored key); any other leaf
            /// still stores onto the resolved base.
            #[must_use = "the YAML-layer operations belong in the plan"]
            pub fn apply(
                &self,
                #apply_param: &mut #resolved_ty,
            ) -> ::anyhow::Result<::std::vec::Vec<(&'static str, crate::canonical_plan::CanonicalOverlay)>> {
                #[allow(unused_mut)]
                let mut operations = ::std::vec::Vec::new();
                #(#yaml_apply_segments)*
                ::std::result::Result::Ok(operations)
            }
        }
    } else {
        quote! {
            /// Apply each YAML-authored value onto the resolved base after
            /// its declared canonical validator accepts it, in declaration
            /// order.
            pub fn apply(&self, #apply_param: &mut #resolved_ty) -> ::anyhow::Result<()> {
                #(#yaml_apply_segments)*
                ::std::result::Result::Ok(())
            }
        }
    };
    let yaml_fragment = (!yaml_fields.is_empty()).then(|| {
        quote! {
            #(#nested_fragments)*

            /// Generated closed Config-v2 decoder fragment for this owner's
            /// canonical options.
            #[derive(Clone, Debug, Default, ::serde::Deserialize)]
            #decode_surface_derive
            #[serde(deny_unknown_fields)]
            pub struct #yaml_struct {
                #(#yaml_fields)*
            }

            impl #yaml_struct {
                #yaml_apply_fn
            }
        }
    });

    let tests = if let Some(generated_cases) = &block.generated_cases {
        generated_case_module(&block.owner, generated_cases, quote!(#(#test_modules)*))?
    } else {
        quote! {
            /// Generated descriptor test cases for the common canonical option
            /// harness.
            #[cfg(test)]
            mod canonical_option_generated_tests {
                use super::*;

                #(#test_modules)*
            }
        }
    };

    // Only an owner that declares `env(...)` binds environment variables.
    let env_fragment = (!env_binding_entries.is_empty()).then(|| {
        quote! {
            /// Generated environment-variable bindings for this owner block,
            /// in declaration order.
            pub static #env_bindings: &[crate::config_env::ConfigEnvField] = &[
                #(#env_binding_entries)*
            ];
        }
    });
    // An owner with no plain option has no field operations.
    let ops_fragment = ops_enum
        .as_ref()
        .filter(|_| !op_variants.is_empty())
        .map(|ops| {
            let resolved_ty = &spec.resolved_ty;
            // Only an authored owner's apply can refuse (`Auto`).
            let apply_fn = if spec.cli_overlay_authored {
                quote! {
                    /// Apply the operation onto the resolved section.
                    pub fn apply(self, target: &mut #resolved_ty) -> ::anyhow::Result<()> {
                        match self {
                            #(#op_apply_arms)*
                        }
                    }
                }
            } else {
                quote! {
                    /// Apply the operation onto the resolved section.
                    pub fn apply(self, target: &mut #resolved_ty) {
                        match self {
                            #(#op_apply_arms)*
                        }
                    }
                }
            };
            quote! {
                /// Generated field operations of this owner's plain options: one
                /// variant per declaration, applied onto the resolved section and
                /// recorded at the declaration's wire store.
                #[derive(Clone, Debug, PartialEq)]
                pub enum #ops {
                    #(#op_variants)*
                }

                impl #ops {
                    #apply_fn

                    /// The declaration's wire store below `run.cfg`.
                    pub fn wire(&self) -> &'static str {
                        match *self {
                            #(#op_wire_arms)*
                        }
                    }
                }
            }
        });

    Ok(quote! {
        #args_fragment
        #yaml_fragment
        #ops_fragment

        /// Generated descriptor inventory for this owner block, in
        /// declaration order.
        pub static #inventory: &[#descriptor::CanonicalOptionDescriptor] = &[
            #(#descriptor_entries)*
        ];

        #env_fragment

        /// Generated section inventory for this owner block: each declared
        /// section's canonical YAML key and accepted aliases, for the owner's
        /// hand-written canonical-key routing (empty when the block declares
        /// no `section(...)` item). The descriptor inventory already routes
        /// the section spellings, so an owner may never read this list; the
        /// gate keeps the static warning-free regardless.
        #[allow(dead_code)]
        pub static #sections_inventory: &[(&'static str, &'static [&'static str])] = &[
            #(#section_static_entries)*
        ];

        /// Generated inventory of the wire paths the CLI-only oracle
        /// converter always authors for this owner's options (each declared
        /// `converter_authors` leaf). Empty for owners whose
        /// defaults stay unauthored; the gate keeps the static warning-free.
        #[allow(dead_code)]
        pub static #converter_authored: &[&'static str] = &[
            #(#converter_authored_entries),*
        ];

        #tests
    })
}

/// The value position of a generated YAML test body: baked scalar text (the
/// switch-precedence `false` and the `auto` rejection), a macro-side sample
/// passed as a format argument, or the in-scope `sample` loop variable
/// captured by the format string.
enum YamlBodyValue<'a> {
    Baked(&'a str),
    Arg(&'a LitStr),
    Sample,
}

/// Escape `{`/`}` so a macro-baked scalar can sit in a generated `format!`
/// template literally.
fn escape_format_literal(value: &str) -> String {
    value.replace('{', "{{").replace('}', "}}")
}

/// The `format!(...)` expression building one authored YAML body at the
/// owner's harness indent. Flat keys keep the single-line form; a nested key
/// (exactly one section deep) emits the section line and an indented leaf
/// line. `required_siblings` (the member's manual-section required siblings
/// plus the option's declared `yaml_companion`, as `(key, sample)` pairs)
/// bakes one line per sibling ahead of the leaf line, so one member's sample
/// compiles the whole section against serde's missing-field rejection and an
/// option whose leaf cannot stand alone authors the companion it needs. It is
/// empty for members of sections without required siblings and for every
/// option that declares no companion.
fn yaml_body_expr(
    key: &YamlKey,
    indent: &LitStr,
    value: YamlBodyValue,
    required_siblings: &[(LitStr, LitStr)],
) -> proc_macro2::TokenStream {
    // Bake the sibling lines' template fragment: the indent stays a runtime
    // placeholder (one extra `#indent` argument per sibling), the sibling key
    // and sample are macro-known text (the sample's braces are escaped). A
    // nested key's siblings sit one level in from the section line; a flat
    // key's siblings share the leaf's own indent.
    let sibling_lines = |prefix: &str| {
        let mut lines = String::new();
        for (sibling_key, sample) in required_siblings {
            lines.push_str(&format!(
                "{{}}{}{}: {}\n",
                prefix,
                sibling_key.value(),
                escape_format_literal(&sample.value())
            ));
        }
        lines
    };
    let nested_siblings = sibling_lines("    ");
    let flat_siblings = sibling_lines("");
    let sibling_args = required_siblings.iter().map(|_| quote!(#indent));
    match (&key.section, value) {
        (None, YamlBodyValue::Baked(value)) => {
            let canonical = &key.canonical;
            let template = LitStr::new(
                &format!(
                    "{}{{}}{{}}: {}\n",
                    flat_siblings,
                    escape_format_literal(value)
                ),
                canonical.span(),
            );
            quote!(format!(#template, #(#sibling_args,)* #indent, #canonical))
        }
        (None, YamlBodyValue::Arg(sample)) => {
            let canonical = &key.canonical;
            let template = LitStr::new(
                &format!("{}{{}}{{}}: {{}}\n", flat_siblings),
                canonical.span(),
            );
            quote!(format!(#template, #(#sibling_args,)* #indent, #canonical, #sample))
        }
        (None, YamlBodyValue::Sample) => {
            let canonical = &key.canonical;
            let template = LitStr::new(
                &format!("{}{{}}{{}}: {{}}\n", flat_siblings),
                canonical.span(),
            );
            quote!(format!(#template, #(#sibling_args,)* #indent, #canonical, sample))
        }
        (Some((section, _, _)), YamlBodyValue::Baked(value)) => {
            let leaf = &key.leaf;
            let template = LitStr::new(
                &format!(
                    "{{}}{{}}:\n{}{{}}    {{}}: {}\n",
                    nested_siblings,
                    escape_format_literal(value)
                ),
                section.span(),
            );
            quote!(format!(#template, #indent, #section, #(#sibling_args,)* #indent, #leaf))
        }
        (Some((section, _, _)), YamlBodyValue::Arg(sample)) => {
            let leaf = &key.leaf;
            let template = LitStr::new(
                &format!("{{}}{{}}:\n{}{{}}    {{}}: {{}}\n", nested_siblings),
                section.span(),
            );
            quote!(
                format!(#template, #indent, #section, #(#sibling_args,)* #indent, #leaf, #sample)
            )
        }
        (Some((section, _, _)), YamlBodyValue::Sample) => {
            let leaf = &key.leaf;
            let template = LitStr::new(
                &format!("{{}}{{}}:\n{}{{}}    {{}}: {{}}\n", nested_siblings),
                section.span(),
            );
            quote!(format!(#template, #indent, #section, #(#sibling_args,)* #indent, #leaf, sample))
        }
    }
}

/// The CLI argv authoring one option's sample: the flag, the sample value, and
/// the option's declared `cli_companion` arguments.
///
/// An option whose value cannot stand alone — a bind host that needs a port to
/// be effective — declares the companion so every generated CLI sample test
/// authors an invocation the resolved runtime accepts, instead of losing that
/// surface's coverage. `sample` is a token stream so a declared literal and a
/// `for sample in […]` loop binding are authored the same way.
fn cli_sample_argv(
    flag: &LitStr,
    sample: proc_macro2::TokenStream,
    companion: &[LitStr],
) -> proc_macro2::TokenStream {
    quote!(&[#flag, #sample, #(#companion),*])
}

/// The YAML lines one option's samples are authored beside: the section's
/// required siblings, then the option's declared `yaml_companion` pairs.
///
/// The companion is the YAML counterpart of `cli_companion`: an option whose
/// leaf cannot stand alone (a bind host with no effective port) declares the
/// sibling lines its body needs, and they join the section's required siblings
/// so every authored body compiles the whole section against the resolved
/// runtime's cross-field rules. Empty for every other option, which keeps its
/// authored bodies byte-identical.
fn yaml_sample_siblings(
    required_siblings: &[(LitStr, LitStr)],
    companion: &[(LitStr, LitStr)],
) -> Vec<(LitStr, LitStr)> {
    required_siblings.iter().chain(companion).cloned().collect()
}

/// Tokens evaluating whether one option's CLI surface was authored on argv,
/// for the generated group policy: a plain `Vec<T>` fragment field is
/// authored when non-empty (the same gate the overlay constructor uses), a
/// `switch` affirm when set, a negation-bearing surface through its fold
/// accessor (a typed `no-…` still authors the group), and every other
/// surface when its `Option` fragment field is `Some`.
fn cli_authored_check(option: &OptionDecl) -> Result<proc_macro2::TokenStream> {
    let cli = option.cli.as_ref().ok_or_else(|| {
        syn::Error::new(
            option.field.span(),
            "group policy members must carry an in-block CLI surface",
        )
    })?;
    let fragment_field = cli_field_ident(cli)?;
    Ok(match (cli.shape, &cli.negation) {
        (_, Some(_)) => {
            let field = &option.field;
            quote!(self.#field().is_some())
        }
        (CliShape::Switch, None) => quote!(self.#fragment_field),
        (CliShape::OptionalValue, None) => quote!(self.#fragment_field.is_some()),
        (CliShape::Value, None) => {
            // A `field = <type>` override owns the fragment field's shape, so
            // the plain-`Vec<T>` check consults the overridden type.
            let ty = cli.field.as_ref().unwrap_or(&option.ty);
            if vector_element_type(ty).is_some() && option_inner_type(ty).is_none() {
                quote!(!self.#fragment_field.is_empty())
            } else {
                quote!(self.#fragment_field.is_some())
            }
        }
    })
}

/// The generated group-policy methods for a `group(...)` declaration:
/// `any_cli_authored()` (the presence gate's trigger over every in-block CLI
/// surface) and `enforce_group_policies(..)` (presence, then the conditional
/// anchor constraint, then the mutex pair — the declaration order). The
/// enforce method takes no argument when the anchor carries an in-block CLI
/// surface; a hand-owned anchor yields the `anchor_authored: bool` parameter
/// form, which the caller computes from the hand field.
fn expand_group_methods(block: &CanonicalOptionsBlock) -> Result<Option<proc_macro2::TokenStream>> {
    let Some(group) = &block.group else {
        return Ok(None);
    };
    let declared = |field: &Ident| {
        block
            .options
            .iter()
            .find(|option| option.field == *field)
            .expect("group fields are validated against the declarations")
    };
    // An anchor-less (mutex-only) group skips `any_cli_authored()` — the
    // presence and conditional gates are its only consumers — and the
    // enforce method takes no anchor parameter.
    let anchor_decl = group.anchor.as_ref().map(declared);

    let member_checks = block
        .options
        .iter()
        .filter(|option| option.cli.is_some())
        .map(cli_authored_check)
        .collect::<Result<Vec<_>>>()?;

    let anchor_cli_check = anchor_decl
        .and_then(|decl| decl.cli.is_some().then(|| cli_authored_check(decl)))
        .transpose()?;
    let (signature, anchor_authored) = match anchor_cli_check {
        Some(check) => (
            quote!(pub fn enforce_group_policies(&self) -> ::anyhow::Result<()>),
            quote!(#check),
        ),
        None if anchor_decl.is_some() => (
            quote!(pub fn enforce_group_policies(
                &self,
                anchor_authored: bool
            ) -> ::anyhow::Result<()>),
            quote!(anchor_authored),
        ),
        None => (
            quote!(pub fn enforce_group_policies(&self) -> ::anyhow::Result<()>),
            quote!(unused),
        ),
    };

    let presence_check = group.presence.as_ref().map(|(message, _)| {
        quote! {
            if !#anchor_authored && self.any_cli_authored() {
                ::anyhow::bail!(#message);
            }
        }
    });

    let conditional_check = group
        .conditional_nonempty
        .as_ref()
        .map(|(condition, message, _)| {
            let anchor_decl =
                anchor_decl.expect("a conditional group declares an anchor (parse-time gate)");
            let condition_check = cli_authored_check(declared(condition))?;
            let anchor_cli = anchor_decl
                .cli
                .as_ref()
                .expect("a conditional anchor carries an in-block CLI surface");
            let anchor_field = cli_field_ident(anchor_cli)?;
            // An `Option<String>` declaration carries the double-`Option`
            // fragment field; a plain `String` declaration carries the
            // single-`Option` one. Both fold to `Option<&str>`.
            let anchor_value = if option_inner_type(&anchor_decl.ty).is_some() {
                quote!(self.#anchor_field.as_ref().and_then(|value| value.as_deref()))
            } else {
                quote!(self.#anchor_field.as_deref())
            };
            Ok::<proc_macro2::TokenStream, syn::Error>(quote! {
                if #condition_check {
                    ::anyhow::ensure!(
                        #anchor_value.is_some_and(|value| !value.trim().is_empty()),
                        #message
                    );
                }
            })
        })
        .transpose()?;

    let mutex_check = group
        .mutex
        .as_ref()
        .map(|(first, second, message, _)| {
            let first_check = cli_authored_check(declared(first))?;
            let second_check = cli_authored_check(declared(second))?;
            Ok::<proc_macro2::TokenStream, syn::Error>(quote! {
                ::anyhow::ensure!(!(#first_check && #second_check), #message);
            })
        })
        .transpose()?;

    // `any_cli_authored` exists for the anchor-relative gates alone; an
    // anchor-less group emits the enforce method by itself.
    let any_cli_authored_method = group.anchor.is_some().then(|| {
        quote! {
            /// Whether any member of this owner group was CLI-authored. The
            /// group-policy presence gate triggers on this: a member flag
            /// without the anchor is rejected.
            pub fn any_cli_authored(&self) -> bool {
                false #(|| #member_checks)*
            }
        }
    });

    Ok(Some(quote! {
        #any_cli_authored_method

        /// Enforce this owner group's policies over the CLI surfaces, in
        /// declaration order: the presence gate, then the conditional anchor
        /// constraint, then the mutex pair. The export builder calls this by
        /// hand where the hand-written check ran, after the per-flag
        /// validators and before the plan is built, so first-error ordering
        /// is unchanged.
        #signature {
            #presence_check
            #conditional_check
            #mutex_check
            ::std::result::Result::Ok(())
        }
    }))
}

/// The generated `mod group_policy` tests for a `group(...)` declaration:
/// each policy's message pinned verbatim on the CLI path (through the raw
/// `compile_cli` harness — never the anchor-injecting owner harness, whose
/// injected anchor would satisfy the gate under test) and, for every arm
/// carrying a YAML message, on the YAML/decode path (through the owner's raw
/// document harness).
fn expand_group_policy_module(
    spec: &OwnerSpec,
    block: &CanonicalOptionsBlock,
) -> Result<Option<proc_macro2::TokenStream>> {
    let Some(group) = &block.group else {
        return Ok(None);
    };
    let declared = |field: &Ident| {
        block
            .options
            .iter()
            .find(|option| option.field == *field)
            .expect("group fields are validated against the declarations")
    };
    let anchor_decl = group.anchor.as_ref().map(declared);
    let yaml_indent = LitStr::new(spec.test_yaml_indent, group.anchor_span());

    // Every YAML-pinned message compiles through the owner's raw document
    // harness; an owner declaring YAML messages must name one.
    let declares_yaml_messages = group
        .presence
        .as_ref()
        .is_some_and(|(_, yaml)| yaml.is_some())
        || group.conditional_nonempty.is_some()
        || group.mutex.is_some();
    let document_harness = if declares_yaml_messages {
        Some(format_ident!(
            "{}",
            spec.test_document_harness.ok_or_else(|| {
                syn::Error::new(
                    group.anchor_span(),
                    format!(
                        "the `{}` owner declares `group(...)` YAML policy messages but names no document harness for the generated YAML pins",
                        block.owner
                    ),
                )
            })?
        ))
    } else {
        None
    };

    let cli_flag_of = |option: &OptionDecl| -> LitStr {
        let cli = option.cli.as_ref().expect("validated CLI surface");
        LitStr::new(&format!("--{}", cli.long.value()), cli.long.span())
    };
    // The argv fragment authoring one member: a bare flag for a switch,
    // flag + first `cli_valid` sample otherwise.
    let cli_argv_of = |option: &OptionDecl| -> Vec<LitStr> {
        let flag = cli_flag_of(option);
        let cli = option.cli.as_ref().expect("validated CLI surface");
        match cli.shape {
            CliShape::Switch => vec![flag],
            _ => vec![
                flag,
                option
                    .samples
                    .cli_valid
                    .first()
                    .expect("non-switch surfaces require cli_valid")
                    .clone(),
            ],
        }
    };
    // Append one `<indent><key>: <value>` line to a baked YAML body. The
    // multi-key conditional/mutex bodies bake flat keys only; a nested key
    // would need section grouping the baked form does not express.
    fn push_flat_line(body: &mut String, indent: &str, key: &YamlKey, value: &str) -> Result<()> {
        if key.section.is_some() {
            return Err(syn::Error::new(
                key.canonical.span(),
                "the `group(...)` YAML pins bake flat-key bodies; a nested key is not supported",
            ));
        }
        body.push_str(&format!("{}{}: {}\n", indent, key.canonical.value(), value));
        Ok(())
    }

    let mut tests: Vec<proc_macro2::TokenStream> = Vec::new();

    if let Some((message, yaml_message)) = &group.presence {
        // Parse time guarantees the anchor for a presence group.
        let anchor_decl =
            anchor_decl.expect("a presence group declares an anchor (parse-time gate)");
        let anchor = group.anchor.as_ref().expect("checked above");
        // One CLI pin per non-anchor member: the member's flag alone (with
        // its first valid sample when it takes a value) must fail the gate.
        for member in block
            .options
            .iter()
            .filter(|option| option.cli.is_some() && option.field != *anchor)
        {
            let test_name = format_ident!("cli_{}_without_the_anchor_is_rejected", member.field);
            let argv = cli_argv_of(member);
            tests.push(quote! {
                #[test]
                fn #test_name() {
                    let error = crate::profile::canonical_option_test_support::compile_cli(&[#(#argv),*])
                        .expect_err("a group member without the anchor must fail the presence gate");
                    let message = format!("{error:#}");
                    assert!(
                        message.contains(#message),
                        "expected the group presence message, got: {message}",
                    );
                }
            });
        }
        // The anchor alone satisfies the gate (the mixed-group pin's passing
        // direction: an anchor-authored argv that passed before the group
        // existed still passes).
        if anchor_decl.cli.is_some() {
            let argv = cli_argv_of(anchor_decl);
            tests.push(quote! {
                #[test]
                fn cli_anchor_alone_is_accepted() {
                    crate::profile::canonical_option_test_support::compile_cli(&[#(#argv),*])
                        .expect("the anchor alone must compile past the group presence gate");
                }
            });
        }
        if let Some(yaml_message) = yaml_message {
            let member = block
                .options
                .iter()
                .find(|option| option.field != *anchor && option.yaml.is_some())
                .ok_or_else(|| {
                    syn::Error::new(
                        group.anchor_span(),
                        "the `presence` YAML message requires a non-anchor member with a YAML surface",
                    )
                })?;
            let key = yaml_key(
                &member.field,
                member.yaml.as_ref().expect("matched on Some"),
                spec.yaml_struct,
            )?;
            let sample = member
                .samples
                .yaml_valid
                .first()
                .expect("yaml surfaces require yaml_valid");
            let body = yaml_body_expr(&key, &yaml_indent, YamlBodyValue::Arg(sample), &[]);
            let harness = document_harness.as_ref().expect("checked above");
            tests.push(quote! {
                #[test]
                fn yaml_member_without_the_anchor_is_rejected() {
                    let body = #body;
                    let error =
                        crate::profile::canonical_option_test_support::#harness(&body, &[])
                            .expect_err("a group member without the anchor must fail the YAML presence gate");
                    let message = format!("{error:#}");
                    assert!(
                        message.contains(#yaml_message),
                        "expected the group YAML presence message, got: {message}",
                    );
                }
            });
        }
    }

    if let Some((condition, cli_message, yaml_message)) = &group.conditional_nonempty {
        // Parse time guarantees the anchor for a conditional group.
        let anchor_decl =
            anchor_decl.expect("a conditional group declares an anchor (parse-time gate)");
        let condition_decl = declared(condition);
        let condition_flag = cli_flag_of(condition_decl);
        let anchor_flag = cli_flag_of(anchor_decl);
        tests.push(quote! {
            #[test]
            fn cli_condition_with_a_blank_anchor_is_rejected() {
                let error = crate::profile::canonical_option_test_support::compile_cli(
                    &[#condition_flag, #anchor_flag, "  "],
                )
                .expect_err("the condition with a trim-empty anchor must fail");
                let message = format!("{error:#}");
                assert!(
                    message.contains(#cli_message),
                    "expected the conditional anchor message, got: {message}",
                );
            }
        });
        // The YAML pins bake flat-key bodies: the condition authored `true`
        // with the anchor absent, and with the anchor trim-empty. Both must
        // fail the hand-written consumption ensure with the declared message.
        let condition_yaml = condition_decl.yaml.as_ref().ok_or_else(|| {
            syn::Error::new(
                condition.span(),
                "the `conditional_nonempty` condition must carry a YAML surface for the generated YAML pin",
            )
        })?;
        let anchor_yaml = anchor_decl.yaml.as_ref().ok_or_else(|| {
            syn::Error::new(
                group.anchor_span(),
                "the `conditional_nonempty` anchor must carry a YAML surface for the generated YAML pin",
            )
        })?;
        let condition_key = yaml_key(&condition_decl.field, condition_yaml, spec.yaml_struct)?;
        let anchor_key = yaml_key(&anchor_decl.field, anchor_yaml, spec.yaml_struct)?;
        let mut absent_body = String::new();
        push_flat_line(
            &mut absent_body,
            spec.test_yaml_indent,
            &condition_key,
            "true",
        )?;
        let mut blank_body = absent_body.clone();
        push_flat_line(
            &mut blank_body,
            spec.test_yaml_indent,
            &anchor_key,
            "\"  \"",
        )?;
        let absent_body = LitStr::new(&absent_body, condition_key.canonical.span());
        let blank_body = LitStr::new(&blank_body, condition_key.canonical.span());
        let harness = document_harness.as_ref().expect("checked above");
        tests.push(quote! {
            #[test]
            fn yaml_condition_with_an_absent_anchor_is_rejected() {
                let error =
                    crate::profile::canonical_option_test_support::#harness(#absent_body, &[])
                        .expect_err("the condition with an absent anchor must fail");
                let message = format!("{error:#}");
                assert!(
                    message.contains(#yaml_message),
                    "expected the conditional YAML message, got: {message}",
                );
            }
            #[test]
            fn yaml_condition_with_a_blank_anchor_is_rejected() {
                let error =
                    crate::profile::canonical_option_test_support::#harness(#blank_body, &[])
                        .expect_err("the condition with a trim-empty anchor must fail");
                let message = format!("{error:#}");
                assert!(
                    message.contains(#yaml_message),
                    "expected the conditional YAML message, got: {message}",
                );
            }
        });
    }

    if let Some((first, second, cli_message, yaml_message)) = &group.mutex {
        let first_decl = declared(first);
        let second_decl = declared(second);
        // The CLI pin authors the anchor (when the group has one and it
        // carries a CLI surface) so the presence and conditional gates pass,
        // then both members.
        let mut argv: Vec<LitStr> = Vec::new();
        if let Some(anchor_decl) = anchor_decl
            && anchor_decl.cli.is_some()
        {
            argv.extend(cli_argv_of(anchor_decl));
        }
        for member in [first_decl, second_decl] {
            if group.anchor.as_ref() == Some(&member.field) {
                continue;
            }
            argv.extend(cli_argv_of(member));
        }
        tests.push(quote! {
            #[test]
            fn cli_mutex_pair_is_rejected() {
                let error = crate::profile::canonical_option_test_support::compile_cli(&[#(#argv),*])
                    .expect_err("the co-authored mutex pair must fail");
                let message = format!("{error:#}");
                assert!(
                    message.contains(#cli_message),
                    "expected the mutex message, got: {message}",
                );
            }
        });
        // The YAML pin authors the anchor (when the group has one and it is
        // YAML-surfaced) plus both members in one flat body.
        let mut body = String::new();
        if let Some(anchor_decl) = anchor_decl
            && let Some(anchor_yaml) = &anchor_decl.yaml
        {
            let sample = anchor_decl
                .samples
                .yaml_valid
                .first()
                .expect("yaml surfaces require yaml_valid");
            let key = yaml_key(&anchor_decl.field, anchor_yaml, spec.yaml_struct)?;
            push_flat_line(&mut body, spec.test_yaml_indent, &key, &sample.value())?;
        }
        for member in [first_decl, second_decl] {
            if group.anchor.as_ref() == Some(&member.field) {
                continue;
            }
            let member_yaml = member.yaml.as_ref().ok_or_else(|| {
                syn::Error::new(
                    member.field.span(),
                    "a `mutex` member must carry a YAML surface for the generated YAML pin",
                )
            })?;
            // A switch authors `true`; a value member authors its first
            // `yaml_valid` sample.
            let value = match &member.cli {
                Some(cli) if cli.shape == CliShape::Switch => "true".to_owned(),
                _ => member
                    .samples
                    .yaml_valid
                    .first()
                    .expect("yaml surfaces require yaml_valid")
                    .value(),
            };
            let key = yaml_key(&member.field, member_yaml, spec.yaml_struct)?;
            push_flat_line(&mut body, spec.test_yaml_indent, &key, &value)?;
        }
        let body = LitStr::new(&body, group.anchor_span());
        let harness = document_harness.as_ref().expect("checked above");
        tests.push(quote! {
            #[test]
            fn yaml_mutex_pair_is_rejected() {
                let error =
                    crate::profile::canonical_option_test_support::#harness(#body, &[])
                        .expect_err("the co-authored mutex pair must fail");
                let message = format!("{error:#}");
                assert!(
                    message.contains(#yaml_message),
                    "expected the mutex YAML message, got: {message}",
                );
            }
        });
    }

    Ok(Some(quote! {
        /// Generated group-policy pins: each declared policy's message,
        /// verbatim, on the CLI path (raw `compile_cli`, never the
        /// anchor-injecting owner harness) and on the YAML/decode path (the
        /// owner's raw document harness).
        mod group_policy {
            use super::*;

            #(#tests)*
        }
    }))
}

/// The harness module the generated tests name, rewritten for a
/// `generated_cases;` block onto the declaring crate's case harness.
const TEST_HARNESS_PATH: [&str; 3] = ["crate", "profile", "canonical_option_test_support"];

/// Where a `generated_cases` block's cases resolve their harness and case
/// type, and the declaring crate's feature that compiles them.
pub(crate) struct GeneratedCases {
    /// Module holding `harness` and `GeneratedOptionCase`
    /// (`crate::generated_cases` by default).
    module: syn::Path,
    /// Cargo feature that exposes the cases to dependents (`test-util` by
    /// default); the declaring crate's own unit tests always compile them.
    feature: LitStr,
}

impl GeneratedCases {
    /// Parse the header after `generated_cases`: nothing (the defaults) or
    /// `(module = <path>, feature = "<name>")`, either key optional.
    fn parse_header(input: ParseStream) -> Result<Self> {
        let mut cases = Self {
            module: syn::parse_quote!(crate::generated_cases),
            feature: LitStr::new("test-util", proc_macro2::Span::call_site()),
        };
        if input.peek(syn::token::Paren) {
            let content;
            syn::parenthesized!(content in input);
            let mut seen = std::collections::BTreeSet::new();
            while !content.is_empty() {
                let key: Ident = content.parse()?;
                if !seen.insert(key.to_string()) {
                    return Err(syn::Error::new(
                        key.span(),
                        format!("duplicate `generated_cases` key `{key}`"),
                    ));
                }
                content.parse::<Token![=]>()?;
                match key.to_string().as_str() {
                    "module" => cases.module = content.parse()?,
                    "feature" => cases.feature = content.parse()?,
                    other => {
                        return Err(syn::Error::new(
                            key.span(),
                            format!(
                                "unknown `generated_cases` key `{other}` (supported keys: module, feature)"
                            ),
                        ));
                    }
                }
                if !content.is_empty() {
                    content.parse::<Token![,]>()?;
                }
            }
        }
        Ok(cases)
    }
}

/// Parse the header after `decode_surface`: nothing (the declaring crate's
/// `crate::option_surface` registry) or `= <path>`.
pub(crate) fn parse_decode_surface(input: ParseStream) -> Result<syn::Path> {
    if input.peek(Token![=]) {
        input.parse::<Token![=]>()?;
        input.parse()
    } else {
        Ok(syn::parse_quote!(crate::option_surface))
    }
}

/// Modules the expansion names at the declaring crate's root.
const OPTIONS_ROOT_MODULES: [&str; 3] = ["canonical_plan", "config_env", "config_shapes"];

/// Rebase every `crate::canonical_plan`, `crate::config_env` and
/// `crate::config_shapes` path in `tokens` onto `root` (`crate::config_env`
/// becomes `<root>::config::env`, `crate::config_shapes` becomes
/// `<root>::config::shapes`), recursing into groups.
/// A declaring crate that mounts those modules below its root names the
/// module with the `options_root = <path>;` header; without it the expansion is
/// returned unchanged.
fn rebase_options_paths(
    tokens: proc_macro2::TokenStream,
    root: Option<&syn::Path>,
) -> proc_macro2::TokenStream {
    use proc_macro2::{Group, Spacing, TokenTree};
    let Some(root) = root else {
        return tokens;
    };
    let trees: Vec<TokenTree> = tokens.into_iter().collect();
    let mut out: Vec<TokenTree> = Vec::with_capacity(trees.len());
    let mut index = 0;
    let colons_at = |at: usize| {
        matches!((trees.get(at), trees.get(at + 1)),
            (Some(TokenTree::Punct(first)), Some(TokenTree::Punct(second)))
                if first.as_char() == ':' && first.spacing() == Spacing::Joint && second.as_char() == ':')
    };
    while index < trees.len() {
        let rebased = matches!(&trees[index], TokenTree::Ident(ident) if ident == "crate")
            && colons_at(index + 1)
            && matches!(trees.get(index + 3), Some(TokenTree::Ident(name))
                if OPTIONS_ROOT_MODULES.iter().any(|module| name == module));
        if rebased {
            out.extend(quote!(#root));
            // `config_env` and `config_shapes` live in the `config` module below
            // the options root; `canonical_plan` is mounted directly on it.
            let leaf = match trees.get(index + 3) {
                Some(TokenTree::Ident(name)) if name == "config_env" => Some(quote!(env)),
                Some(TokenTree::Ident(name)) if name == "config_shapes" => Some(quote!(shapes)),
                _ => None,
            };
            if let Some(leaf) = leaf {
                out.extend(quote!(::config::#leaf));
                index += 4;
            } else {
                index += 1;
            }
            continue;
        }
        match &trees[index] {
            TokenTree::Group(group) => {
                let mut rewritten = Group::new(
                    group.delimiter(),
                    rebase_options_paths(group.stream(), Some(root)),
                );
                rewritten.set_span(group.span());
                out.push(TokenTree::Group(rewritten));
            }
            other => out.push(other.clone()),
        }
        index += 1;
    }
    out.into_iter().collect()
}

/// Rewrite every `crate::profile::canonical_option_test_support` path in
/// `tokens` onto `<module>::harness`, recursing into groups.
fn rewrite_harness_paths(
    tokens: proc_macro2::TokenStream,
    module: &syn::Path,
) -> proc_macro2::TokenStream {
    use proc_macro2::{Group, Spacing, TokenTree};
    let trees: Vec<TokenTree> = tokens.into_iter().collect();
    let mut out: Vec<TokenTree> = Vec::with_capacity(trees.len());
    let mut index = 0;
    // A path segment boundary is the two-token `::` punctuation.
    let is_colons = |trees: &[TokenTree], at: usize| {
        matches!((trees.get(at), trees.get(at + 1)),
            (Some(TokenTree::Punct(first)), Some(TokenTree::Punct(second)))
                if first.as_char() == ':' && first.spacing() == Spacing::Joint && second.as_char() == ':')
    };
    let is_ident = |trees: &[TokenTree], at: usize, name: &str| matches!(trees.get(at), Some(TokenTree::Ident(ident)) if ident == name);
    while index < trees.len() {
        let matched = is_ident(&trees, index, TEST_HARNESS_PATH[0])
            && is_colons(&trees, index + 1)
            && is_ident(&trees, index + 3, TEST_HARNESS_PATH[1])
            && is_colons(&trees, index + 4)
            && is_ident(&trees, index + 6, TEST_HARNESS_PATH[2]);
        if matched {
            out.extend(quote!(#module::harness));
            index += 7;
            continue;
        }
        match &trees[index] {
            TokenTree::Group(group) => {
                let mut rewritten = Group::new(
                    group.delimiter(),
                    rewrite_harness_paths(group.stream(), module),
                );
                rewritten.set_span(group.span());
                out.push(TokenTree::Group(rewritten));
            }
            other => out.push(other.clone()),
        }
        index += 1;
    }
    out.into_iter().collect()
}

/// One generated case found in the test-module tree: the `cfg` attributes
/// it inherits from its enclosing modules plus its own, and its module path.
struct GeneratedCase {
    cfgs: Vec<syn::Attribute>,
    path: Vec<Ident>,
}

/// Turn every `#[test]` function under `items` into a crate-visible case
/// function and record it; modules become crate-visible so the case table
/// at the root can name every case.
fn collect_generated_cases(
    items: &mut [syn::Item],
    prefix: &[Ident],
    inherited: &[syn::Attribute],
    cases: &mut Vec<GeneratedCase>,
) {
    let crate_visible: syn::Visibility = syn::parse_quote!(pub(crate));
    for item in items {
        match item {
            syn::Item::Fn(function) => {
                let before = function.attrs.len();
                function
                    .attrs
                    .retain(|attribute| !attribute.path().is_ident("test"));
                if function.attrs.len() == before {
                    continue;
                }
                function.vis = crate_visible.clone();
                let mut cfgs = inherited.to_vec();
                cfgs.extend(
                    function
                        .attrs
                        .iter()
                        .filter(|attribute| attribute.path().is_ident("cfg"))
                        .cloned(),
                );
                let mut path = prefix.to_vec();
                path.push(function.sig.ident.clone());
                cases.push(GeneratedCase { cfgs, path });
            }
            syn::Item::Mod(module) => {
                module.vis = crate_visible.clone();
                let mut cfgs = inherited.to_vec();
                cfgs.extend(
                    module
                        .attrs
                        .iter()
                        .filter(|attribute| attribute.path().is_ident("cfg"))
                        .cloned(),
                );
                let mut path = prefix.to_vec();
                path.push(module.ident.clone());
                if let Some((_, nested)) = module.content.as_mut() {
                    collect_generated_cases(nested, &path, &cfgs, cases);
                }
            }
            _ => {}
        }
    }
}

/// Emit a `generated_cases;` block's descriptor tests as harness-driven
/// cases: the same test bodies, run by the declaring crate's dependents
/// through `crate::generated_cases::harness`, and listed by `cases()`.
fn generated_case_module(
    owner: &Ident,
    generated_cases: &GeneratedCases,
    test_modules: proc_macro2::TokenStream,
) -> Result<proc_macro2::TokenStream> {
    let module = &generated_cases.module;
    let feature = &generated_cases.feature;
    let rewritten = rewrite_harness_paths(test_modules, module);
    let mut file: syn::File = syn::parse2(rewritten)?;
    let mut cases = Vec::new();
    collect_generated_cases(&mut file.items, &[], &[], &mut cases);
    let items = &file.items;
    let pushes = cases.iter().map(|case| {
        let cfgs = &case.cfgs;
        let path = &case.path;
        let name = LitStr::new(
            &std::iter::once(owner.to_string())
                .chain(path.iter().map(Ident::to_string))
                .collect::<Vec<_>>()
                .join("::"),
            owner.span(),
        );
        quote! {
            #(#cfgs)*
            cases.push(#module::GeneratedOptionCase {
                name: #name,
                run: #(#path)::*,
            });
        }
    });
    Ok(quote! {
        /// Generated descriptor cases for the common canonical option harness,
        /// run by the
        /// crate that owns the profile compiler. Gated like every test-only
        /// item: the declaring crate's unit tests, or its `#feature` feature.
        #[cfg(any(test, feature = #feature))]
        pub mod canonical_option_generated_cases {
            #[allow(unused_imports)]
            use super::*;

            #(#items)*

            /// Every generated case of this owner block, in declaration order.
            pub fn cases() -> ::std::vec::Vec<#module::GeneratedOptionCase> {
                let mut cases = ::std::vec::Vec::new();
                #(#pushes)*
                cases
            }
        }
    })
}

/// Existing non-direct-store declarations are themselves reviewable reasons;
/// an owner/option header is needed only when no such structural fact applies.
fn generated_test_exclusions(
    spec: &OwnerSpec,
    owner: &GeneratedTestExclusions,
    option: &OptionDecl,
    section: Option<&SectionDecl>,
) -> GeneratedTestExclusions {
    let mut exclusions = GeneratedTestExclusions {
        provenance: option
            .generated_tests
            .provenance
            .clone()
            .or_else(|| owner.provenance.clone()),
        sweep: option
            .generated_tests
            .sweep
            .clone()
            .or_else(|| owner.sweep.clone()),
        omission: option
            .generated_tests
            .omission
            .clone()
            .or_else(|| owner.omission.clone()),
        auto: option
            .generated_tests
            .auto
            .clone()
            .or_else(|| owner.auto.clone()),
        routing: option
            .generated_tests
            .routing
            .clone()
            .or_else(|| owner.routing.clone()),
    };
    // The sweep coordinate path is the option's document path relative to the
    // benchmark root (resolve_sweep_dot_path refuses the redundant
    // "benchmark." prefix). A path that still names the sweep section itself
    // or a document-root non-sweepable field has no sweep grammar.
    if exclusions.sweep.is_none() && option.yaml.is_some() {
        let path = option_path(
            spec.path_prefix,
            option
                .yaml
                .as_ref()
                .map(|yaml| yaml.canonical.value())
                .as_deref(),
            &option.field.to_string(),
        );
        let relative = path.strip_prefix("benchmark.").unwrap_or(&path);
        if matches!(
            relative.split('.').next(),
            Some("sweep" | "multi_run" | "random_seed")
        ) {
            exclusions.sweep.get_or_insert_with(|| {
                LitStr::new(
                    "the option path is not a sweepable axis (it names the sweep control or a document-root field)",
                    option.field.span(),
                )
            });
        }
    }
    // Options on the document root or the multi_run section don't record a
    // YAML-layer operation, so they have no input_config_fields provenance
    // projection to assert.
    if spec.path_prefix.is_empty() || spec.path_prefix == "multi_run" {
        exclusions.provenance.get_or_insert_with(|| {
            LitStr::new(
                "the option's provenance is not recorded in the input_config_fields projection",
                option.field.span(),
            )
        });
    }
    let non_direct = if option.wire_derived.is_some() {
        Some("wire = derived declares no direct per-option run store")
    } else if section.is_some_and(|section| section.apply_manual.is_some()) {
        Some("the declared manual section projects its members jointly")
    } else if option.cli_fold.is_some()
        || option
            .cli
            .as_ref()
            .is_some_and(|cli| cli.construct.is_some())
    {
        Some("the declared CLI fold/constructor projects multiple fields jointly")
    } else if option.fold_into.is_some() {
        Some("fold_into projects this option through another option's store")
    } else {
        None
    };
    if let Some(reason) = non_direct {
        let reason = LitStr::new(reason, option.field.span());
        exclusions.provenance.get_or_insert_with(|| reason.clone());
        exclusions.sweep.get_or_insert(reason);
    }
    if option.yaml.is_none() {
        exclusions.sweep.get_or_insert_with(|| {
            LitStr::new(
                "the CLI-only declaration has no Config v2 sample grammar",
                option.field.span(),
            )
        });
    }
    if matches!(option.absence, AbsencePolicy::Required) {
        exclusions.provenance.get_or_insert_with(|| {
            LitStr::new(
                "absence = required cannot produce a run with this option omitted",
                option.field.span(),
            )
        });
    }
    // The omission harness asserts the declared default materializes on the
    // wire only for a direct-store `absence = default` option. A required or
    // grouped absence has no declared default to materialize, and a
    // derived/manual projection keeps a hand-owned wire store, so the
    // omission test there asserts compile-success only. Anything else needs
    // an explicit `generated_tests(omission = "...")` reason (for example a
    // materializer that resolves an unauthored value past the declared
    // default, like the runtime stats interval's per-UI cadence).
    if exclusions.omission.is_none()
        && (!matches!(option.absence, AbsencePolicy::Default(_))
            || option.wire_derived.is_some()
            || section.is_some_and(|section| section.apply_manual.is_some())
            || option
                .yaml
                .as_ref()
                .is_some_and(|yaml| yaml.apply_manual.is_some()))
    {
        exclusions.omission = Some(LitStr::new(
            "the omission harness asserts compile-success only for this declaration's projection",
            option.field.span(),
        ));
    }
    // The Config-v2 overlay routing harness drives this option's CLI flag
    // above the owner's Config-v2 base and asserts the flag takes effect or
    // is refused. It states its own requirements rather than inheriting the
    // provenance slot's: a CLI surface to drive, a direct wire store at the
    // path the generated `wire()` helper walks (a fold, constructor, manual
    // apply, or `wire = "<store>"` override projects somewhere else), and an
    // absence the unauthored base can express. Every other declaration states
    // why it cannot carry the proof.
    if exclusions.routing.is_none() {
        let direct_wire = option.wire_derived.is_none()
            && option.wire_store.is_none()
            && option.cli_fold.is_none()
            && option.fold_into.is_none()
            && !option
                .cli
                .as_ref()
                .is_some_and(|cli| cli.construct.is_some())
            && !section.is_some_and(|section| section.apply_manual.is_some())
            && !option
                .yaml
                .as_ref()
                .is_some_and(|yaml| yaml.apply_manual.is_some());
        if option.cli.is_none() {
            exclusions.routing = Some(LitStr::new(
                "the declaration authors no CLI surface, so no flag can be driven above a Config-v2 base",
                option.field.span(),
            ));
        } else if !direct_wire {
            exclusions.routing = Some(LitStr::new(
                "the declaration has no direct wire store at its declared path (a fold, constructor, manual apply, or wire-store override projects it elsewhere), so the driven value cannot be asserted",
                option.field.span(),
            ));
        } else if matches!(option.absence, AbsencePolicy::Required) {
            exclusions.routing = Some(LitStr::new(
                "absence = required: this declaration imposes presence on its own base, so the harness's unauthored-base premise is not established for it",
                option.field.span(),
            ));
        }
    }
    exclusions
}

fn expand_layer_contract_tests(
    spec: &OwnerSpec,
    option: &OptionDecl,
    exclusions: &GeneratedTestExclusions,
    key: Option<&YamlKey>,
    // The section's required siblings joined with the option's declared
    // `yaml_companion`; the caller owns that combination so it happens once.
    sibling_samples: &[(LitStr, LitStr)],
    provenance_path: &LitStr,
    cli_provenance_path: &LitStr,
) -> Result<Vec<proc_macro2::TokenStream>> {
    let mut tests = Vec::new();
    let inventory = format_ident!("{}", spec.inventory);
    let field = LitStr::new(&option.field.to_string(), option.field.span());
    let provenance_covered = exclusions.provenance.is_none();
    let sweep_covered = exclusions.sweep.is_none();
    let omission_covered = exclusions.omission.is_none();
    let auto_covered = exclusions.auto.is_none();
    let routing_covered = exclusions.routing.is_none();
    tests.push(quote! {
        #[test]
        fn generated_contract_coverage_is_explicit() {
            let descriptor = #inventory.iter().find(|option| option.field == #field)
                .expect("the generated option is inventoried");
            assert_eq!(descriptor.provenance_test_exclusion.is_none(), #provenance_covered);
            assert_eq!(descriptor.sweep_test_exclusion.is_none(), #sweep_covered);
            assert_eq!(descriptor.omission_test_exclusion.is_none(), #omission_covered);
            assert_eq!(descriptor.auto_test_exclusion.is_none(), #auto_covered);
            assert_eq!(descriptor.routing_test_exclusion.is_none(), #routing_covered);
            for reason in [descriptor.provenance_test_exclusion, descriptor.sweep_test_exclusion, descriptor.omission_test_exclusion, descriptor.auto_test_exclusion, descriptor.routing_test_exclusion].into_iter().flatten() {
                assert!(!reason.trim().is_empty(), "exclusions must explain the missing proof");
            }
        }
    });
    let harness = format_ident!("{}", spec.test_yaml_harness);
    let cli_harness = format_ident!("{}", spec.test_cli_harness);
    let indent = LitStr::new(spec.test_yaml_indent, option.field.span());
    let omission = option
        .yaml
        .as_ref()
        .and_then(|yaml| yaml.omission_body.clone())
        .unwrap_or_else(|| LitStr::new("", option.field.span()));
    let cli = option.cli.as_ref().map(|cli| {
        let flag = LitStr::new(&format!("--{}", cli.long.value()), cli.long.span());
        if cli.shape == CliShape::Switch {
            quote!(&[#flag])
        } else {
            let sample = &option.samples.cli_valid[0];
            cli_sample_argv(&flag, quote!(#sample), &option.samples.cli_companion)
        }
    });
    if provenance_covered {
        tests.push(quote! {
            #[test]
            fn omitted_option_is_not_in_input_config_fields() {
                let document = crate::profile::canonical_option_test_support::#harness(#omission, &[])
                    .expect("compile the omitted option");
                crate::profile::canonical_option_test_support::assert_generated_provenance(&document, #provenance_path, false);
            }
        });
        if let Some(key) = key {
            let sample = &option.samples.yaml_valid[0];
            let body = yaml_body_expr(key, &indent, YamlBodyValue::Arg(sample), sibling_samples);
            tests.push(quote! {
                #[test]
                fn yaml_authored_option_is_in_input_config_fields() {
                    let body = #body;
                    let document = crate::profile::canonical_option_test_support::#harness(&body, &[])
                        .expect("compile YAML-authored provenance");
                    crate::profile::canonical_option_test_support::assert_generated_provenance(&document, #provenance_path, true);
                }
            });
        }
        if let Some(argv) = &cli {
            tests.push(quote! {
                #[test]
                fn cli_authored_option_is_in_input_config_fields() {
                    let document = crate::profile::canonical_option_test_support::#cli_harness(#argv)
                        .expect("compile CLI-authored provenance");
                    crate::profile::canonical_option_test_support::assert_generated_provenance(&document, #cli_provenance_path, true);
                }
            });
        }
        // The environment layer's operation records its store path in
        // input_config_fields like every other non-YAML layer: with the
        // option omitted on every other source, the env-authored value alone
        // must mark the field. An env-bound switch authors no value and has
        // no samples; the precedence arms reject that combination, so skip
        // the provenance emission here rather than panic on the missing
        // sample.
        if let Some(environment) = &option.env
            && let Some(sample) = option
                .samples
                .yaml_valid
                .first()
                .or(option.samples.cli_valid.first())
        {
            let var = &environment.var;
            tests.push(quote! {
                #[test]
                fn environment_authored_option_is_in_input_config_fields() {
                    let document = crate::profile::canonical_option_test_support::compile_environment_yaml(
                        crate::profile::canonical_option_test_support::#harness, #omission, &[], #var, ::std::option::Option::Some(#sample),
                    ).expect("compile environment-authored provenance under the environment lock");
                    crate::profile::canonical_option_test_support::assert_generated_provenance(&document, #provenance_path, true);
                }
            });
        }
    }
    if let Some(key) = key {
        if sweep_covered {
            let sample = &option.samples.yaml_valid[0];
            let body = yaml_body_expr(key, &indent, YamlBodyValue::Arg(sample), sibling_samples);
            // The sweep coordinate path is the option's document path
            // relative to the benchmark root (resolve_sweep_dot_path refuses
            // the redundant "benchmark." prefix), keyed by the canonical
            // spelling (the two-stage decode maps case twins).
            let path = {
                let mut segments: Vec<String> = spec
                    .path_prefix
                    .split('.')
                    .filter(|segment| !segment.is_empty())
                    .map(str::to_owned)
                    .collect();
                segments.extend(key.canonical.value().split('.').map(str::to_owned));
                let path = segments.join(".");
                let stripped = path.strip_prefix("benchmark.").unwrap_or(path.as_str());
                LitStr::new(stripped, option.field.span())
            };
            let expected = sample_expected_binding(
                option,
                quote!(#sample),
                "parse the coordinate sample",
                SampleSurface::Yaml,
            );
            let assertion = wire_value_assertion(
                spec,
                option,
                quote!(expected),
                quote!("the run must equal the Config v2 coordinate"),
            );
            tests.push(quote! {
                #[test]
                fn config_sweep_coordinate_round_trips_to_the_resolved_run() {
                    let body = #body;
                    let document = crate::profile::canonical_option_test_support::compile_sweep_yaml(
                        crate::profile::canonical_option_test_support::#harness, &body, &[], #path, #sample,
                    ).expect("compile a declaration-derived Config v2 sweep coordinate");
                    #expected
                    #assertion
                }
            });
            if let (Some(argv), Some(cli_surface)) = (&cli, &option.cli) {
                let (binding, assertion) = if cli_surface.shape == CliShape::Switch {
                    (
                        quote!(),
                        quote!(assert_eq!(*wire(&document), true, "the scalar CLI flag must replay above the coordinate");),
                    )
                } else {
                    let sample = &option.samples.cli_valid[0];
                    (
                        sample_expected_binding(
                            option,
                            quote!(#sample),
                            "parse the scalar CLI sample",
                            SampleSurface::Cli,
                        ),
                        wire_value_assertion(
                            spec,
                            option,
                            quote!(expected),
                            quote!("the scalar CLI flag must replay above the coordinate"),
                        ),
                    )
                };
                // Switch replay must conflict with the coordinate, not prove
                // `true` over `true`. Other kinds use the declared YAML samples.
                let coordinate = if cli_surface.shape == CliShape::Switch {
                    LitStr::new("false", option.field.span())
                } else {
                    option
                        .samples
                        .yaml_valid
                        .last()
                        .expect("YAML sample")
                        .clone()
                };
                tests.push(quote! {
                    #[test]
                    fn scalar_cli_flag_replays_above_the_config_sweep_coordinate() {
                        let body = #body;
                        let document = crate::profile::canonical_option_test_support::compile_sweep_yaml(
                            crate::profile::canonical_option_test_support::#harness, &body, #argv, #path, #coordinate,
                        ).expect("compile scalar CLI replay above the Config v2 coordinate");
                        #binding
                        #assertion
                    }
                });
            }
        }
        if let Some(environment) = &option.env {
            let var = &environment.var;
            let samples = &option.samples.yaml_valid;
            let env_sample = &samples[0];
            let yaml_sample = samples.last().expect("env option has YAML samples");
            let body = yaml_body_expr(
                key,
                &indent,
                YamlBodyValue::Arg(yaml_sample),
                sibling_samples,
            );
            let env_binding = sample_expected_binding(
                option,
                quote!(#env_sample),
                "parse the env sample",
                SampleSurface::Yaml,
            );
            // The omission iteration authors nothing but the environment
            // value, so an option whose value cannot stand alone needs its
            // declared companion on argv here too: the companion authors a
            // different option, so the precedence claim for this one is
            // unchanged.
            let companion = &option.samples.cli_companion;
            if environment.fallback {
                // A fallback variable only fills an unauthored value: the
                // authored YAML sample must win, and the variable must still
                // fill the omission body. Equal samples would let the authored
                // iteration pass under either precedence, so refuse them.
                if env_sample.value() == yaml_sample.value() {
                    return Err(syn::Error::new(
                        env_sample.span(),
                        "fallback env options require two distinct `yaml_valid` samples for the precedence test",
                    ));
                }
                let yaml_binding = sample_expected_binding(
                    option,
                    quote!(#yaml_sample),
                    "parse the YAML sample",
                    SampleSurface::Yaml,
                );
                let yaml_assertion = wire_value_assertion(
                    spec,
                    option,
                    quote!(expected),
                    quote!("authored YAML must override the environment fallback"),
                );
                let env_assertion = wire_value_assertion(
                    spec,
                    option,
                    quote!(expected),
                    quote!("the environment fallback must fill an unauthored value"),
                );
                tests.push(quote! {
                    #[test]
                    fn environment_fallback_yields_to_yaml_and_fills_omission() {
                        let body = #body;
                        {
                            let document = crate::profile::canonical_option_test_support::compile_environment_yaml(
                                crate::profile::canonical_option_test_support::#harness, &body, &[#(#companion),*], #var, ::std::option::Option::Some(#env_sample),
                            ).expect("compile an authored value above the environment fallback under the environment lock");
                            #yaml_binding
                            #yaml_assertion
                        }
                        let document = crate::profile::canonical_option_test_support::compile_environment_yaml(
                            crate::profile::canonical_option_test_support::#harness, #omission, &[#(#companion),*], #var, ::std::option::Option::Some(#env_sample),
                        ).expect("compile the environment fallback under the environment lock");
                        #env_binding
                        #env_assertion
                    }
                });
            } else {
                let assertion = wire_value_assertion(
                    spec,
                    option,
                    quote!(expected),
                    quote!("environment must override YAML"),
                );
                tests.push(quote! {
                    #[test]
                    fn environment_explicit_value_overrides_yaml_and_omission() {
                        let body = #body;
                        for body in [body.as_str(), #omission] {
                            let document = crate::profile::canonical_option_test_support::compile_environment_yaml(
                                crate::profile::canonical_option_test_support::#harness, body, &[#(#companion),*], #var, ::std::option::Option::Some(#env_sample),
                            ).expect("compile an environment-authored value under the environment lock");
                            #env_binding
                            #assertion
                        }
                    }
                });
            }
            if let Some(argv) = &cli {
                let cli_surface = option.cli.as_ref().expect("CLI surface");
                let sample = &option.samples.cli_valid[0];
                let binding = sample_expected_binding(
                    option,
                    quote!(#sample),
                    "parse CLI above env",
                    SampleSurface::Cli,
                );
                let assertion = wire_value_assertion(
                    spec,
                    option,
                    quote!(expected),
                    quote!("CLI must override environment and YAML"),
                );
                let env_sample = samples
                    .iter()
                    .find(|sample| sample.value() != option.samples.cli_valid[0].value())
                    .unwrap_or(env_sample);
                if cli_surface.shape == CliShape::Switch {
                    return Err(syn::Error::new(
                        cli_surface.long.span(),
                        "env-bound switches require explicit value samples for precedence tests",
                    ));
                }
                tests.push(quote! {
                    #[test]
                    fn cli_explicit_value_overrides_environment_and_yaml() {
                        let body = #body;
                        let document = crate::profile::canonical_option_test_support::compile_environment_yaml(
                            crate::profile::canonical_option_test_support::#harness, &body, #argv, #var, ::std::option::Option::Some(#env_sample),
                        ).expect("compile CLI above env above YAML under the environment lock");
                        #binding
                        #assertion
                    }
                });
            }
            // The environment layer sits above the YAML layer, and a Config
            // v2 sweep coordinate is YAML-layer:
            // the env value must win over the coordinate, unless the variable
            // is a fallback that the coordinate's own authored value shadows.
            if sweep_covered {
                let path = {
                    // Same canonical-spelling path as the round-trip test.
                    let mut segments: Vec<String> = spec
                        .path_prefix
                        .split('.')
                        .filter(|segment| !segment.is_empty())
                        .map(str::to_owned)
                        .collect();
                    segments.extend(key.canonical.value().split('.').map(str::to_owned));
                    let path = segments.join(".");
                    let stripped = path.strip_prefix("benchmark.").unwrap_or(path.as_str());
                    LitStr::new(stripped, option.field.span())
                };
                let coordinate = samples.last().expect("env option has YAML samples");
                if environment.fallback {
                    let binding = sample_expected_binding(
                        option,
                        quote!(#coordinate),
                        "parse the coordinate sample",
                        SampleSurface::Yaml,
                    );
                    let assertion = wire_value_assertion(
                        spec,
                        option,
                        quote!(expected),
                        quote!(
                            "the Config v2 sweep coordinate must override the environment fallback"
                        ),
                    );
                    tests.push(quote! {
                        #[test]
                        fn config_sweep_coordinate_overrides_the_environment_fallback() {
                            // The coordinate must resolve against a populated
                            // section: use the YAML body (the section's
                            // required siblings plus the sample) so the path
                            // exists.
                            let body = #body;
                            let document = crate::profile::canonical_option_test_support::compile_environment_sweep_yaml(
                                crate::profile::canonical_option_test_support::#harness, &body, &[], #var, ::std::option::Option::Some(#env_sample), #path, #coordinate,
                            ).expect("compile the Config v2 coordinate above the environment fallback under the environment lock");
                            #binding
                            #assertion
                        }
                    });
                } else {
                    let assertion = wire_value_assertion(
                        spec,
                        option,
                        quote!(expected),
                        quote!("environment must override the Config v2 sweep coordinate"),
                    );
                    tests.push(quote! {
                        #[test]
                        fn environment_explicit_value_overrides_the_config_sweep_coordinate() {
                            // The coordinate must resolve against a populated
                            // section: use the YAML body (the section's
                            // required siblings plus the sample) so the path
                            // exists.
                            let body = #body;
                            let document = crate::profile::canonical_option_test_support::compile_environment_sweep_yaml(
                                crate::profile::canonical_option_test_support::#harness, &body, &[], #var, ::std::option::Option::Some(#env_sample), #path, #coordinate,
                            ).expect("compile environment above the Config v2 coordinate under the environment lock");
                            #env_binding
                            #assertion
                        }
                    });
                }
            }
        }
    } else if let Some(environment) = &option.env {
        // An env-bound switch authors no value and declares no samples; the
        // generated precedence tests need explicit value samples, so fail
        // closed at the declaration before any sample lookup.
        if let Some(cli_surface) = &option.cli
            && cli_surface.shape == CliShape::Switch
        {
            return Err(syn::Error::new(
                cli_surface.long.span(),
                "env-bound switches require explicit value samples for precedence tests",
            ));
        }
        // An env-bound option with no Config v2 surface still owes the
        // env-layer precedence proof: the env value must materialize over
        // omission, and an explicit CLI value must override it. The owner's
        // YAML harness compiles the empty (omission) document with the
        // environment locked.
        let var = &environment.var;
        let env_sample = &option.samples.cli_valid[0];
        let binding = sample_expected_binding(
            option,
            quote!(#env_sample),
            "parse the env sample",
            SampleSurface::Cli,
        );
        let assertion = wire_value_assertion(
            spec,
            option,
            quote!(expected),
            quote!("environment must override omission"),
        );
        tests.push(quote! {
            #[test]
            fn environment_explicit_value_overrides_omission() {
                let document = crate::profile::canonical_option_test_support::compile_environment_yaml(
                    crate::profile::canonical_option_test_support::#harness, #omission, &[], #var, ::std::option::Option::Some(#env_sample),
                ).expect("compile an environment-authored value under the environment lock");
                #binding
                #assertion
            }
        });
        if let Some(argv) = &cli {
            // The CLI-over-env proof needs a distinct env value: with a
            // single declared sample the two layers author the same value
            // and no ordering is proven, so fail closed at the declaration.
            let Some(env_sample) = option
                .samples
                .cli_valid
                .iter()
                .find(|sample| sample.value() != option.samples.cli_valid[0].value())
            else {
                return Err(syn::Error::new(
                    option.samples.cli_valid[0].span(),
                    "env-bound CLI-only options require two distinct `cli_valid` samples for the CLI-over-environment precedence test",
                ));
            };
            let sample = &option.samples.cli_valid[0];
            let binding = sample_expected_binding(
                option,
                quote!(#sample),
                "parse CLI above env",
                SampleSurface::Cli,
            );
            let assertion = wire_value_assertion(
                spec,
                option,
                quote!(expected),
                quote!("CLI must override environment"),
            );
            tests.push(quote! {
                #[test]
                fn cli_explicit_value_overrides_environment() {
                    let document = crate::profile::canonical_option_test_support::compile_environment_yaml(
                        crate::profile::canonical_option_test_support::#harness, #omission, #argv, #var, ::std::option::Option::Some(#env_sample),
                    ).expect("compile CLI above env under the environment lock");
                    #binding
                    #assertion
                }
            });
        }
    }
    Ok(tests)
}

fn expand_test_module(
    spec: &OwnerSpec,
    option: &OptionDecl,
    test_exclusions: &GeneratedTestExclusions,
    fold_primary: Option<&Ident>,
    member_section: Option<&SectionDecl>,
    required_sibling_samples: &[(LitStr, LitStr)],
) -> Result<proc_macro2::TokenStream> {
    let field = &option.field;
    let cfgs = &option.cfgs;
    // The option's declared `yaml_companion` lines join the section's required
    // siblings, so every authored body whose leaf cannot stand alone (a bind
    // host with no effective port) still compiles the whole section. This is
    // the one place the combination happens: the combined list is what the
    // layer-contract helper below receives too.
    let required_sibling_samples =
        yaml_sample_siblings(required_sibling_samples, &option.samples.yaml_companion);
    let required_sibling_samples = required_sibling_samples.as_slice();
    // A declaration may exclude the `auto`-rejection pair when the option's
    // own contract cannot produce that rejection (a free-form string whose
    // literal `auto` the source grammar accepts), exactly as the provenance,
    // sweep, and omission slots exclude theirs.
    let auto_covered = test_exclusions.auto.is_none();
    // The Config-v2 overlay routing harness: the flag driven above the
    // owner's unauthored Config-v2 base, asserting it takes effect or is
    // refused. Excluded where no CLI surface exists, where the declaration
    // has no direct wire store at its declared path, or where it is
    // `absence = required`.
    let routing_covered = test_exclusions.routing.is_none();
    // `wire = derived` (valid only with yaml `apply = manual`): the leaf has
    // no direct wire field, so the omission, precedence, and valid-sample
    // tests assert compile-success only; the invalid/auto rejections still
    // pin the authored grammar. A manual SECTION member gets the same
    // compile-success-only treatment without declaring it per leaf: the
    // section item emits no apply, so the member's wire store is hand-owned.
    let wire_derived = option.wire_derived.is_some()
        || member_section.is_some_and(|section| section.apply_manual.is_some())
        || option
            .yaml
            .as_ref()
            .is_some_and(|yaml| yaml.apply_manual.is_some());
    // A fold-constructor primary (`construct`) or member (`cli_fold`)
    // projects its CLI-authored values through the hand-written constructor,
    // not a per-option wire field, so its CLI-involving generated tests
    // assert compile-success only. YAML-involving tests are unaffected: a
    // construct primary's YAML surface keeps its full wire assertions.
    let cli_compile_only = option.cli_fold.is_some()
        || option
            .cli
            .as_ref()
            .is_some_and(|cli| cli.construct.is_some());
    let cli_asserts_compile_only = wire_derived || cli_compile_only;
    let wire_keys = spec
        .wire_prefix
        .iter()
        .map(|key| LitStr::new(key, field.span()))
        .collect::<Vec<_>>();
    // Flat options resolve at `<wire_prefix>.<field>`; a nested YAML leaf
    // resolves at `<wire_prefix>.<section>.<leaf>`, the resolved model's
    // field names being the derived snake idents. A fold secondary has no
    // wire tail of its own: its tests target the primary's resolved field
    // (the fold's output).
    let parsed_key = option
        .yaml
        .as_ref()
        .map(|yaml| yaml_key(field, yaml, spec.yaml_struct))
        .transpose()?;
    let wire_tail: Vec<LitStr> = if let Some(primary) = fold_primary {
        vec![LitStr::new(&primary.to_string(), primary.span())]
    } else {
        match &parsed_key {
            Some(YamlKey {
                section: Some((_, section_ident, _)),
                leaf_ident,
                ..
            }) => vec![
                LitStr::new(&section_ident.to_string(), field.span()),
                LitStr::new(&leaf_ident.to_string(), field.span()),
            ],
            _ => vec![LitStr::new(&field.to_string(), field.span())],
        }
    };
    // The omission test compiles an empty body by default (omission on every
    // participating source). A leaf declaring `omission_body` overrides it:
    // a plain-value leaf in an absentable section needs the section present
    // for the sink to materialize the leaf's default on the wire.
    let omission_body = option
        .yaml
        .as_ref()
        .and_then(|yaml| yaml.omission_body.clone())
        .unwrap_or_else(|| LitStr::new("", field.span()));
    // YAML samples compile through the owner's document harness: endpoint
    // bodies splice four-space-indented under `benchmark.endpoint`; metrics
    // bodies splice four-space-indented under `benchmark.metrics`; artifacts
    // bodies splice four-space-indented under `benchmark.artifacts`; root
    // bodies splice unindented at the Config-v2 document root.
    let yaml_harness = format_ident!("{}", spec.test_yaml_harness);
    let yaml_indent = LitStr::new(spec.test_yaml_indent, field.span());
    let cli_harness = format_ident!("{}", spec.test_cli_harness);
    let provenance_path = option.wire_store.clone().unwrap_or_else(|| {
        let path = spec
            .wire_prefix
            .strip_prefix(&["run", "cfg"])
            .unwrap_or(&[])
            .iter()
            .copied()
            .chain(
                wire_tail
                    .iter()
                    .map(|segment| segment.value())
                    .collect::<Vec<_>>()
                    .iter()
                    .map(String::as_str),
            )
            .collect::<Vec<_>>()
            .join(".");
        LitStr::new(&path, field.span())
    });
    // A grouped member's CLI surface authors through the section-level
    // overlay (the grouped constructor packs the whole section into one
    // operation keyed at the section), so the stack-derived provenance
    // records the section key, not the member leaf. The YAML arm keeps the
    // leaf path: an authored document fragment carries the member itself.
    let cli_provenance_path = if option.wire_store.is_none()
        && matches!(option.absence, AbsencePolicy::Grouped(_))
        && wire_tail.len() > 1
    {
        let path = spec
            .wire_prefix
            .strip_prefix(&["run", "cfg"])
            .unwrap_or(&[])
            .iter()
            .copied()
            .chain(
                wire_tail[..wire_tail.len() - 1]
                    .iter()
                    .map(|segment| segment.value())
                    .collect::<Vec<_>>()
                    .iter()
                    .map(String::as_str),
            )
            .collect::<Vec<_>>()
            .join(".");
        LitStr::new(&path, field.span())
    } else {
        provenance_path.clone()
    };
    let mut tests = expand_layer_contract_tests(
        spec,
        option,
        test_exclusions,
        parsed_key.as_ref(),
        required_sibling_samples,
        &provenance_path,
        &cli_provenance_path,
    )?;

    if let AbsencePolicy::Default(default) = &option.absence {
        // A declaration may additionally exclude the default-materialization
        // assertion (`generated_tests(omission = "...")`) when the wire store
        // is direct but omission resolves past the declared default — for
        // example a materializer that fills the per-UI cadence for an
        // unauthored stats interval. The test still compiles the omitted
        // document and references the default function.
        if wire_derived || test_exclusions.omission.is_some() {
            // A derived-wire leaf has no direct wire field: the omission
            // test asserts compile-success only, still exercising the
            // declared default function.
            tests.push(quote! {
                #[test]
                fn omitted_on_every_participating_source_uses_the_declared_default() {
                    crate::profile::canonical_option_test_support::#yaml_harness(#omission_body, &[])
                        .expect("compile a profile without the authored option");
                    let _ = #default();
                }
            });
        } else if option.wire_omits_default {
            // The decode-back targets the enclosing wire section's resolved
            // model field by the declaration ident, which only a flat leaf's
            // layout satisfies (a nested leaf's field lives on the resolved
            // section struct, not the section itself).
            if matches!(
                &parsed_key,
                Some(YamlKey {
                    section: Some(_),
                    ..
                })
            ) {
                return Err(syn::Error::new(
                    field.span(),
                    format!(
                        "canonical option `{field}` declares `wire_omits_default` on a nested YAML leaf; the decode-back targets the enclosing wire section, so only flat leaves are supported"
                    ),
                ));
            }
            let resolved_ty = &spec.resolved_ty;
            tests.push(quote! {
                #[test]
                fn omitted_on_every_participating_source_uses_the_declared_default() {
                    let document =
                        crate::profile::canonical_option_test_support::#yaml_harness(#omission_body, &[])
                            .expect("compile a profile without the authored option");
                    assert!(
                        wire(&document).is_null(),
                        "omission projects to wire absence: the resolved model skip-serializes the declared canonical default"
                    );
                    let mut section = &document;
                    for key in [#(#wire_keys,)*] {
                        section = &section[key];
                    }
                    let resolved: #resolved_ty = ::serde_json::from_value(section.clone())
                        .expect("decode the resolved wire section");
                    assert_eq!(
                        resolved.#field,
                        #default(),
                        "omission must materialize the declared canonical default"
                    );
                }
            });
        } else {
            let assertion = wire_value_assertion(
                spec,
                option,
                quote!(#default()),
                quote!("omission must materialize the declared canonical default"),
            );
            tests.push(quote! {
                #[test]
                fn omitted_on_every_participating_source_uses_the_declared_default() {
                    let document =
                        crate::profile::canonical_option_test_support::#yaml_harness(#omission_body, &[])
                            .expect("compile a profile without the authored option");
                    #assertion
                }
            });
        }
    }

    let cli_flag = option
        .cli
        .as_ref()
        .map(|cli| LitStr::new(&format!("--{}", cli.long.value()), cli.long.span()));
    let is_switch = option
        .cli
        .as_ref()
        .is_some_and(|cli| cli.shape == CliShape::Switch);

    if let (Some(flag), Some(key)) = (&cli_flag, &parsed_key) {
        if is_switch {
            // A switch authors no value, so the value-precedence test cannot
            // exist; pin instead that the bare flag authors `true` and
            // replaces an explicit YAML `false` (the switch surface's
            // precedence proof). A derived-wire or constructor-projected leaf
            // asserts compile-success only.
            let body = yaml_body_expr(
                key,
                &yaml_indent,
                YamlBodyValue::Baked("false"),
                required_sibling_samples,
            );
            if cli_asserts_compile_only {
                tests.push(quote! {
                    #[test]
                    fn cli_bare_flag_projects_true_over_the_yaml_explicit_value() {
                        let body = #body;
                        crate::profile::canonical_option_test_support::#yaml_harness(
                            &body,
                            &[#flag],
                        )
                        .expect("compile a bare-flag CLI-over-YAML profile");
                    }
                });
            } else {
                tests.push(quote! {
                    #[test]
                    fn cli_bare_flag_projects_true_over_the_yaml_explicit_value() {
                        let body = #body;
                        let document =
                            crate::profile::canonical_option_test_support::#yaml_harness(
                                &body,
                                &[#flag],
                            )
                            .expect("compile a bare-flag CLI-over-YAML profile");
                        assert_eq!(
                            *wire(&document),
                            true,
                            "a bare switch flag must author `true` and replace an explicit YAML value",
                        );
                    }
                });
            }
        } else if cli_asserts_compile_only {
            // A derived-wire or constructor-projected leaf's precedence test
            // asserts compile-success only.
            let cli_sample = &option.samples.cli_valid[0];
            let yaml_sample = &option.samples.yaml_valid[0];
            let body = yaml_body_expr(
                key,
                &yaml_indent,
                YamlBodyValue::Arg(yaml_sample),
                required_sibling_samples,
            );
            let argv = cli_sample_argv(flag, quote!(#cli_sample), &option.samples.cli_companion);
            tests.push(quote! {
                #[test]
                fn cli_explicit_value_overrides_the_yaml_explicit_value() {
                    let body = #body;
                    crate::profile::canonical_option_test_support::#yaml_harness(
                        &body,
                        #argv,
                    )
                    .expect("compile a CLI-over-YAML profile");
                }
            });
        } else {
            let cli_sample = &option.samples.cli_valid[0];
            let yaml_sample = &option.samples.yaml_valid[0];
            let body = yaml_body_expr(
                key,
                &yaml_indent,
                YamlBodyValue::Arg(yaml_sample),
                required_sibling_samples,
            );
            let argv = cli_sample_argv(flag, quote!(#cli_sample), &option.samples.cli_companion);
            let binding = sample_expected_binding(
                option,
                quote!(#cli_sample),
                "parse the declared CLI sample",
                SampleSurface::Cli,
            );
            let assertion = wire_value_assertion(
                spec,
                option,
                quote!(expected),
                quote!("an explicit CLI value must replace an explicit YAML value"),
            );
            tests.push(quote! {
                #[test]
                fn cli_explicit_value_overrides_the_yaml_explicit_value() {
                    let body = #body;
                    let document =
                        crate::profile::canonical_option_test_support::#yaml_harness(
                            &body,
                            #argv,
                        )
                        .expect("compile a CLI-over-YAML profile");
                    #binding
                    #assertion
                }
            });
        }
    } else if let (Some(flag), None) = (&cli_flag, &option.yaml)
        && is_switch
    {
        if cli_asserts_compile_only {
            // A derived-wire or constructor-projected switch has no direct
            // wire field: the bare-flag test asserts compile-success only.
            tests.push(quote! {
                #[test]
                fn cli_bare_flag_projects_true() {
                    crate::profile::canonical_option_test_support::#cli_harness(&[#flag])
                        .expect("compile a bare-flag CLI profile");
                }
            });
        } else {
            tests.push(quote! {
                #[test]
                fn cli_bare_flag_projects_true() {
                    let document =
                        crate::profile::canonical_option_test_support::#cli_harness(&[#flag])
                            .expect("compile a bare-flag CLI profile");
                    assert_eq!(
                        *wire(&document),
                        true,
                        "a bare switch flag must author `true`",
                    );
                }
            });
        }
    }

    if let Some(key) = &parsed_key {
        // A union-section member's invalid-sample assertion names the
        // SECTION's canonical key rather than the dotted member key:
        // serde's untagged variant fallthrough discards the inner variants'
        // errors, so under the two-stage section capture the tracked path
        // for a member decode failure inside the union is the section key
        // itself.
        let canonical = if member_section.is_some_and(|section| section.union.is_some()) {
            &key.section
                .as_ref()
                .expect("a union section member's YAML key is nested")
                .0
        } else {
            &key.canonical
        };
        let valid = &option.samples.yaml_valid;
        let invalid = &option.samples.yaml_invalid;
        // An option with no authored grammar for a case declares no samples
        // for it; an empty list skips that test rather than emitting a
        // type-inference-breaking empty loop.
        if !valid.is_empty() {
            let body = yaml_body_expr(
                key,
                &yaml_indent,
                YamlBodyValue::Sample,
                required_sibling_samples,
            );
            if wire_derived {
                // A derived-wire leaf's valid-sample test asserts
                // compile-success only.
                tests.push(quote! {
                    #[test]
                    fn yaml_explicit_values_project_to_the_resolved_run() {
                        for sample in [#(#valid),*] {
                            let body = #body;
                            crate::profile::canonical_option_test_support::#yaml_harness(&body, &[])
                                .expect("compile a YAML-authored value");
                        }
                    }
                });
            } else {
                let binding = sample_expected_binding(
                    option,
                    quote!(sample),
                    "parse the declared YAML sample",
                    SampleSurface::Yaml,
                );
                let assertion = wire_value_assertion(
                    spec,
                    option,
                    quote!(expected),
                    quote!("yaml sample {sample}"),
                );
                tests.push(quote! {
                    #[test]
                    fn yaml_explicit_values_project_to_the_resolved_run() {
                        for sample in [#(#valid),*] {
                            let body = #body;
                            let document =
                                crate::profile::canonical_option_test_support::#yaml_harness(&body, &[])
                                    .expect("compile a YAML-authored value");
                            #binding
                            #assertion
                        }
                    }
                });
            }
        }
        if !invalid.is_empty() {
            let body = yaml_body_expr(
                key,
                &yaml_indent,
                YamlBodyValue::Sample,
                required_sibling_samples,
            );
            tests.push(quote! {
                #[test]
                fn yaml_invalid_values_are_rejected() {
                    for sample in [#(#invalid),*] {
                        let body = #body;
                        let error =
                            crate::profile::canonical_option_test_support::#yaml_harness(&body, &[])
                                .expect_err("an invalid YAML value must fail compilation");
                        let message = format!("{error:#}");
                        assert!(
                            message.contains(#canonical),
                            "the failure must name the canonical YAML key: {message}",
                        );
                    }
                }
            });
        }
        if matches!(option.auto, AutoPolicy::Forbidden) && auto_covered {
            let body = yaml_body_expr(
                key,
                &yaml_indent,
                YamlBodyValue::Baked("auto"),
                required_sibling_samples,
            );
            tests.push(quote! {
                #[test]
                fn yaml_auto_is_rejected_when_the_policy_forbids_it() {
                    let body = #body;
                    let error =
                        crate::profile::canonical_option_test_support::#yaml_harness(&body, &[])
                            .expect_err("YAML `auto` must fail when the auto policy forbids it");
                    let message = format!("{error:#}");
                    assert!(
                        message.contains("auto"),
                        "the failure must echo the rejected `auto` value: {message}",
                    );
                }
            });
        }
    }

    if let Some(flag) = cli_flag {
        let valid = &option.samples.cli_valid;
        let companion = &option.samples.cli_companion;
        let invalid = &option.samples.cli_invalid;
        let argv = cli_sample_argv(&flag, quote!(sample), companion);
        if !valid.is_empty() {
            if cli_asserts_compile_only {
                // A derived-wire or constructor-projected leaf's valid-sample
                // test asserts compile-success only.
                tests.push(quote! {
                    #[test]
                    fn cli_explicit_values_project_to_the_resolved_run() {
                        for sample in [#(#valid),*] {
                            crate::profile::canonical_option_test_support::#cli_harness(#argv)
                                .expect("compile a CLI-authored value");
                        }
                    }
                });
            } else {
                let binding = sample_expected_binding(
                    option,
                    quote!(sample),
                    "parse the declared CLI sample",
                    SampleSurface::Cli,
                );
                let assertion = wire_value_assertion(
                    spec,
                    option,
                    quote!(expected),
                    quote!("cli sample {sample}"),
                );
                tests.push(quote! {
                    #[test]
                    fn cli_explicit_values_project_to_the_resolved_run() {
                        for sample in [#(#valid),*] {
                            let document =
                                crate::profile::canonical_option_test_support::#cli_harness(#argv)
                                    .expect("compile a CLI-authored value");
                            #binding
                            #assertion
                        }
                    }
                });
            }
        }
        // The Config-v2 overlay guarantee: a declared CLI flag driven above a
        // Config-v2 base must take effect or be refused — never resolve
        // successfully while ignoring what the user asked for. The base is
        // the owner's document with nothing authored for this option, so a
        // flag that the `--config` path silently drops resolves to the base's
        // default instead of the declared sample and fails here.
        //
        // Two limits are deliberate and match the oracle
        // (`test_routed_field_never_silently_no_ops`): a refusal is the
        // acceptable alternative — it is loud, and loud is the property this
        // harness protects, even when the refusal is a cross-field anchor
        // gate rather than a routing decision; and a declared sample that
        // happens to equal the base's resolved default cannot distinguish
        // "took effect" from "silently dropped", so a value declaration in
        // that position owes a second, distinct sample. A switch's affirm is
        // one value, so a switch that declares a negation is driven in both
        // directions; a negation-less switch whose affirm equals the resolved
        // default owes a `generated_tests(routing = ...)` exclusion.
        if routing_covered {
            let driven: Vec<proc_macro2::TokenStream> = if is_switch {
                // The affirm, plus the negation when the surface declares one:
                // a switch whose affirm equals the resolved default (`true`)
                // is only distinguishable from a silent drop by its `false`
                // direction.
                let negation = option.cli.as_ref().and_then(|cli| cli.negation.as_ref());
                let mut arms = vec![(quote!(&[#flag, #(#companion),*]), quote!(true))];
                if let Some(negation) = negation {
                    let neg_flag = LitStr::new(&format!("--{}", negation.value()), negation.span());
                    arms.push((quote!(&[#neg_flag, #(#companion),*]), quote!(false)));
                }
                arms.into_iter()
                    .map(|(argv, expected)| {
                        quote! {
                            match crate::profile::canonical_option_test_support::#yaml_harness(
                                #omission_body,
                                #argv,
                            ) {
                                // Refused: loud, which is the acceptable alternative.
                                ::core::result::Result::Err(_) => {}
                                ::core::result::Result::Ok(document) => {
                                    observed = true;
                                    distinct |= *wire(&document) != *wire(&base);
                                    assert_eq!(
                                        *wire(&document),
                                        #expected,
                                        "a switch flag must take effect above a Config-v2 base",
                                    );
                                }
                            }
                        }
                    })
                    .collect()
            } else {
                valid
                    .iter()
                    .map(|sample| {
                        let argv = cli_sample_argv(&flag, quote!(#sample), companion);
                        let binding = sample_expected_binding(
                            option,
                            quote!(#sample),
                            "parse the declared CLI sample",
                            SampleSurface::Cli,
                        );
                        let assertion = wire_value_assertion(
                            spec,
                            option,
                            quote!(expected),
                            quote!("the CLI flag must take effect above a Config-v2 base"),
                        );
                        quote! {
                            match crate::profile::canonical_option_test_support::#yaml_harness(
                                #omission_body,
                                #argv,
                            ) {
                                // Refused: loud, which is the acceptable alternative.
                                ::core::result::Result::Err(_) => {}
                                ::core::result::Result::Ok(document) => {
                                    observed = true;
                                    distinct |= *wire(&document) != *wire(&base);
                                    #binding
                                    #assertion
                                }
                            }
                        }
                    })
                    .collect()
            };
            tests.push(quote! {
                #[test]
                fn cli_flag_takes_effect_over_a_config_base_or_is_refused() {
                    // The base must compile with the option unauthored, or the
                    // driven comparisons below would prove nothing.
                    let base = crate::profile::canonical_option_test_support::#yaml_harness(
                        #omission_body,
                        &[],
                    )
                    .expect("compile the Config-v2 base");
                    // A driven sample that resolves must differ from the base:
                    // a declaration whose every resolving sample equals what
                    // the unauthored base already holds cannot distinguish a
                    // routed flag from a silently dropped one, so it owes a
                    // distinct sample or a `generated_tests(routing = ...)`
                    // exclusion. A declaration whose every driven sample is
                    // refused still passes, because refusal is loud and loud
                    // is the acceptable alternative; for it this proof checks
                    // nothing.
                    let mut observed = false;
                    let mut distinct = false;
                    #(#driven)*
                    assert!(
                        !observed || distinct,
                        "every declared sample resolves to the value the unauthored Config-v2 base already holds, so this proof cannot detect a silently dropped flag",
                    );
                }
            });
        }
        if !invalid.is_empty() {
            tests.push(quote! {
                #[test]
                fn cli_invalid_values_are_rejected() {
                    for sample in [#(#invalid),*] {
                        let error =
                            crate::profile::canonical_option_test_support::#cli_harness(&[#flag, sample])
                                .expect_err("an invalid CLI value must fail compilation");
                        let message = format!("{error:#}");
                        assert!(
                            message.contains(#flag),
                            "the failure must name the CLI flag: {message}",
                        );
                    }
                }
            });
        }
        // A switch authors no value, so there is no CLI `auto` grammar to
        // reject (the flag's valueless surface cannot spell it).
        if !is_switch && matches!(option.auto, AutoPolicy::Forbidden) && auto_covered {
            let argv = cli_sample_argv(&flag, quote!("auto"), companion);
            tests.push(quote! {
                #[test]
                fn cli_auto_is_rejected_when_the_policy_forbids_it() {
                    let error =
                        crate::profile::canonical_option_test_support::#cli_harness(#argv)
                            .expect_err("CLI `auto` must fail when the auto policy forbids it");
                    let message = format!("{error:#}");
                    assert!(
                        message.contains(#flag),
                        "the failure must name the CLI flag: {message}",
                    );
                }
            });
        }
    }

    // The negation pair's two pinned behaviors: the bare `no-…` flag projects
    // `false` (over a YAML-authored `true` when the YAML surface participates),
    // and the affirm-plus-negation pair fails with a clap conflict naming the
    // negation flag.
    if let Some(cli) = &option.cli
        && let Some(negation) = &cli.negation
    {
        let neg_flag = LitStr::new(&format!("--{}", negation.value()), negation.span());
        let affirm_flag = LitStr::new(&format!("--{}", cli.long.value()), cli.long.span());
        if let Some(key) = &parsed_key {
            let body = yaml_body_expr(
                key,
                &yaml_indent,
                YamlBodyValue::Baked("true"),
                required_sibling_samples,
            );
            tests.push(quote! {
                #[test]
                fn cli_bare_negation_projects_false_over_the_yaml_explicit_value() {
                    let body = #body;
                    let document =
                        crate::profile::canonical_option_test_support::#yaml_harness(
                            &body,
                            &[#neg_flag],
                        )
                        .expect("compile a bare-negation CLI-over-YAML profile");
                    assert_eq!(
                        *wire(&document),
                        false,
                        "a bare negation flag must author `false` and replace an explicit YAML value",
                    );
                }
            });
        } else if cli_asserts_compile_only {
            // A derived-wire negation has no direct wire field: the bare
            // negation asserts compile-success only, like its affirm.
            tests.push(quote! {
                #[test]
                fn cli_bare_negation_projects_false() {
                    crate::profile::canonical_option_test_support::#cli_harness(&[#neg_flag])
                        .expect("compile a bare-negation CLI profile");
                }
            });
        } else {
            tests.push(quote! {
                #[test]
                fn cli_bare_negation_projects_false() {
                    let document =
                        crate::profile::canonical_option_test_support::#cli_harness(&[#neg_flag])
                            .expect("compile a bare-negation CLI profile");
                    assert_eq!(
                        *wire(&document),
                        false,
                        "a bare negation flag must author `false`",
                    );
                }
            });
        }
        tests.push(quote! {
            #[test]
            fn cli_affirm_and_negation_conflict() {
                let error =
                    crate::profile::canonical_option_test_support::#cli_harness(
                        &[#affirm_flag, #neg_flag],
                    )
                    .expect_err("the affirm and negation flags must conflict");
                let message = format!("{error:#}");
                assert!(
                    message.contains(#neg_flag),
                    "the conflict must name the negation flag: {message}",
                );
            }
        });
    }

    // With `wire = derived` no generated test reads the wire helper. A
    // CLI-only fold-constructor primary or member has no YAML-involving tests
    // either, so its wire helper is likewise unread.
    let wire_allow = (wire_derived || (cli_compile_only && option.yaml.is_none()))
        .then(|| quote!(#[allow(dead_code)]));
    Ok(quote! {
        #(#cfgs)*
        mod #field {
            use super::*;

            #wire_allow
            fn wire(document: &::serde_json::Value) -> &::serde_json::Value {
                let mut current = document;
                for key in [#(#wire_keys,)* #(#wire_tail),*] {
                    current = &current[key];
                }
                current
            }

            #(#tests)*
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_yaml_sample_uses_explicit_hygienic_argument() {
        let indent = syn::parse_quote!("    ");
        for canonical in ["timeout", "steadyState.fraction"] {
            let yaml: YamlSurface =
                parse_yaml_surface(&syn::parse_quote!(yaml(canonical = #canonical))).unwrap();
            let key = yaml_key(&syn::parse_quote!(value), &yaml, "FixtureYaml").unwrap();
            let tokens = yaml_body_expr(&key, &indent, YamlBodyValue::Sample, &[]);
            let text = tokens.to_string();
            assert!(
                !text.contains("{sample}"),
                "implicit capture takes the input literal's hygiene: {text}"
            );
            assert!(
                text.ends_with(", sample)"),
                "the generated loop binding is a positional argument: {text}"
            );
            syn::parse2::<syn::Expr>(tokens).unwrap();
        }
    }

    #[test]
    fn owner_path_is_required_and_preserves_nested_paths() {
        assert!(syn::parse2::<OwnedOptions>(quote!(owner = compare;)).is_err());
        let invocation: OwnedOptions = syn::parse2(quote! {
            owner_path = ::renamed::config::authoring;
            model_path = ::renamed::config::model;
            env_error_path = ::renamed::env::EnvError;
            owner = compare;
            #[option(cli(long = "verbose", shape = switch, help = "Verbose"))]
            verbose: bool;
        })
        .unwrap();
        let tokens = list::expand(
            syn::parse2(invocation.body).unwrap(),
            &invocation.owner_path,
            &invocation.model_path,
            &invocation.env_error_path,
        )
        .unwrap();
        let text = tokens.to_string();
        assert!(
            text.contains(":: renamed :: config :: authoring :: descriptor"),
            "{text}"
        );
        syn::parse2::<syn::File>(tokens).unwrap();
    }

    #[test]
    fn config_decode_keys_owner_path() {
        let input: DeriveInput = syn::parse_quote! {
            #[config_decode_keys(owner = ::renamed::metadata)]
            struct Example { required: String, optional: Option<u64> }
        };
        let tokens = expand_config_decode_keys(&input).unwrap();
        let text = tokens.to_string();
        assert!(
            text.contains(":: renamed :: metadata :: CONFIG_DECODE_STRUCTS"),
            "{text}"
        );
        assert!(
            text.contains(":: renamed :: metadata :: ConfigDecodeField"),
            "{text}"
        );
        syn::parse2::<syn::File>(tokens).unwrap();
        let missing: DeriveInput = syn::parse_quote!(
            struct Missing {
                value: String,
            }
        );
        assert!(
            expand_config_decode_keys(&missing)
                .unwrap_err()
                .to_string()
                .contains("required")
        );
        for attrs in [
            quote!(owner = one, owner = two),
            quote!(unknown = one),
            quote!(owner = "invalid"),
        ] {
            let invalid: DeriveInput = syn::parse_quote! {
                #[config_decode_keys(#attrs)]
                struct Invalid { value: String }
            };
            assert!(expand_config_decode_keys(&invalid).is_err());
        }
    }

    #[test]
    fn cli_dialects_share_surface_refusals() {
        for body in [
            quote!(long = "count", long = "other", help = "Count"),
            quote!(long = "count", help = " "),
            quote!(long = "count", help = "Count", heading = " "),
            quote!(
                long = "count",
                help = "Count",
                construct = build,
                pack = pack
            ),
            quote!(long = "request_count", help = "Count"),
            quote!(long = "count", help = "Count", negation_help = "Other"),
        ] {
            let list: MetaList = syn::parse_quote!(cli(#body));
            assert!(parse_cli_surface(&list).is_err(), "{body}");
            assert!(
                list.parse_args_with(|input: ParseStream| list::parse_cli(
                    input,
                    list.span(),
                    false
                ))
                .is_err(),
                "{body}"
            );
        }
    }

    #[test]
    fn env_keys_are_unique_and_names_are_scoped() {
        for body in [
            quote!(var = "", type_hint = "int", apply = apply),
            quote!(var = "COUNT", type_hint = "int", apply = apply),
            quote!(var = "AIPERF_", type_hint = "int", apply = apply),
            quote!(
                var = "AIPERF_COUNT",
                var = "AIPERF_OTHER",
                type_hint = "int",
                apply = apply
            ),
            quote!(
                var = "AIPERF_COUNT",
                type_hint = "int",
                apply = apply,
                apply = other
            ),
            quote!(
                var = "AIPERF_COUNT",
                type_hint = "int",
                type_hint = "bool",
                apply = apply
            ),
            quote!(
                var = "AIPERF_COUNT",
                type_hint = "int",
                apply = apply,
                host_local,
                host_local
            ),
            quote!(
                var = "AIPERF_COUNT",
                type_hint = "int",
                apply = apply,
                fallback,
                fallback
            ),
        ] {
            let list: MetaList = syn::parse_quote!(env(#body));
            assert!(parse_env_surface(&list).is_err(), "{body}");
        }
    }

    #[test]
    fn env_fallback_flag_selects_fallback_precedence() {
        let list: MetaList = syn::parse_quote!(env(
            var = "AIPERF_COUNT",
            type_hint = "int",
            apply = apply,
            fallback
        ));
        let surface = parse_env_surface(&list).expect("a fallback env surface parses");
        assert!(surface.fallback);
        assert!(!surface.host_local);
        let list: MetaList =
            syn::parse_quote!(env(var = "AIPERF_COUNT", type_hint = "int", apply = apply));
        assert!(
            !parse_env_surface(&list)
                .expect("an ordinary env surface parses")
                .fallback
        );
    }

    #[test]
    fn case_helpers_agree_on_leading_capitals_and_underscores() {
        for (input, expected) in [
            ("Foo", "foo"),
            ("fooBar", "foo_bar"),
            ("foo_Bar", "foo_bar"),
            ("HTTPServer", "h_t_t_p_server"),
        ] {
            assert_eq!(snake_case(input), expected);
        }
        assert_eq!(case_counterpart("Foo").as_deref(), Some("foo"));
        assert_eq!(
            yaml_segment_ident("foo_Bar", proc_macro2::Span::call_site())
                .unwrap()
                .to_string(),
            "foo_bar"
        );
    }

    #[test]
    fn generated_helpers_use_qualified_paths() {
        fn check(tokens: proc_macro2::TokenStream) {
            use proc_macro2::TokenTree;
            let tokens: Vec<_> = tokens.into_iter().collect();
            for (index, token) in tokens.iter().enumerate() {
                if let TokenTree::Group(group) = token {
                    check(group.stream());
                }
                if let TokenTree::Ident(ident) = token {
                    let name = ident.to_string();
                    let vec_new = name == "Vec"
                        && tokens.get(index + 3).is_some_and(
                            |token| matches!(token, TokenTree::Ident(ident) if ident == "new"),
                        );
                    if matches!(name.as_str(), "Some" | "None" | "Ok" | "Err") || vec_new {
                        assert!(index >= 2 && tokens[index - 2..index].iter().all(|token| matches!(token, TokenTree::Punct(punct) if punct.as_char() == ':')), "unqualified helper {name}");
                    }
                }
            }
        }
        let block = syn::parse2::<CanonicalOptionsBlock>(quote! {
            owner = endpoint;
            #[option(
                cli(long = "streaming", help = "Streaming", shape = "switch", negation = "no-streaming"),
                yaml(canonical = "streaming"),
                absence = grouped(policy), validate = accept, auto = forbidden,
                samples(yaml_valid = ["true"], yaml_invalid = ["bad"]),
            )]
            streaming: bool;
        }).unwrap();
        let tokens = expand(
            block,
            &syn::parse_quote!(::descriptor_owner::authoring),
            &syn::parse_quote!(::descriptor_owner::model),
            &syn::parse_quote!(::descriptor_owner::env::EnvError),
        )
        .unwrap();
        let text = tokens.to_string();
        assert!(!text.contains("clap"));
        assert!(text.contains("CanonicalCliArgs"));
        assert!(text.contains(":: anyhow :: Result"));
        check(tokens);
    }

    /// The decode registry, the generated-case module and its feature are
    /// block parameters; the bare header items keep the declaring crate's
    /// `crate::option_surface`, `crate::generated_cases` and `test-util`.
    #[test]
    fn decode_surface_and_generated_cases_are_parameters() {
        fn expand_text(header: proc_macro2::TokenStream) -> String {
            let block = syn::parse2::<CanonicalOptionsBlock>(quote! {
                owner = endpoint;
                #header
                #[option(
                    cli(long = "streaming", help = "Streaming", shape = "switch"),
                    yaml(canonical = "streaming"),
                    absence = grouped(policy), validate = accept, auto = forbidden,
                    samples(yaml_valid = ["true"], yaml_invalid = ["bad"]),
                )]
                streaming: bool;
            })
            .unwrap();
            expand(
                block,
                &syn::parse_quote!(::descriptor_owner::authoring),
                &syn::parse_quote!(::descriptor_owner::model),
                &syn::parse_quote!(::descriptor_owner::env::EnvError),
            )
            .unwrap()
            .to_string()
        }
        let defaults = expand_text(quote!(decode_surface; generated_cases;));
        assert!(
            defaults.contains("owner = crate :: option_surface"),
            "{defaults}"
        );
        assert!(defaults.contains("crate :: generated_cases :: GeneratedOptionCase"));
        assert!(
            defaults.contains("cfg (any (test , feature = \"test-util\"))"),
            "{defaults}"
        );
        let named = expand_text(quote! {
            decode_surface = crate::owners::registry;
            generated_cases(module = crate::cases, feature = "cases");
        });
        assert!(
            named.contains("owner = crate :: owners :: registry"),
            "{named}"
        );
        assert!(
            named.contains("crate :: cases :: GeneratedOptionCase"),
            "{named}"
        );
        assert!(
            named.contains("cfg (any (test , feature = \"cases\"))"),
            "{named}"
        );
        assert!(!named.contains("generated_cases :: harness"), "{named}");
        assert!(!named.contains("test-util"), "{named}");
    }

    #[test]
    fn owner_defaults_reject_duplicate_keys() {
        assert!(
            syn::parse2::<list::ListBlock>(quote! {
                owner = dataset;
                defaults(validate = first, validate = second);
                #[option(yaml(canonical = "name"))]
                name: String;
            })
            .is_err()
        );
    }

    #[test]
    fn yaml_keys_cannot_be_empty_or_contain_whitespace() {
        for key in ["", " ", "foo bar", "\t", "sec. foo"] {
            let key = LitStr::new(key, proc_macro2::Span::call_site());
            assert!(validate_yaml_spelling(&key).is_err());
        }
    }

    #[test]
    fn cli_only_env_option_generates_env_layer_tests() {
        let block = syn::parse2::<CanonicalOptionsBlock>(quote! {
            owner = endpoint;
            #[option(
                env(var = "AIPERF_STREAM_RATE", type_hint = "f64", apply = crate::config_env::apply_stream_rate),
                cli(long = "stream-rate", help = "Stream rate"),
                absence = grouped(lower_cli_streams), validate = accept, auto = forbidden,
                samples(cli_valid = ["1.5", "2.5"], cli_invalid = ["bad"]),
            )]
            stream_rate: f64;
        })
        .unwrap();
        let tokens = expand(
            block,
            &syn::parse_quote!(::descriptor_owner::authoring),
            &syn::parse_quote!(::descriptor_owner::model),
            &syn::parse_quote!(::descriptor_owner::env::EnvError),
        )
        .unwrap()
        .to_string();
        assert!(tokens.contains("environment_explicit_value_overrides_omission"));
        assert!(tokens.contains("cli_explicit_value_overrides_environment"));
        assert!(tokens.contains("environment_authored_option_is_in_input_config_fields"));
    }

    /// A `fallback` variable generates the authored-YAML-wins precedence test
    /// instead of the ordinary environment-over-YAML one, and refuses samples
    /// that could not tell the authored value from the environment value.
    #[test]
    fn fallback_env_option_generates_fallback_precedence_tests() {
        fn expand_with(yaml_valid: proc_macro2::TokenStream) -> Result<String> {
            let block = syn::parse2::<CanonicalOptionsBlock>(quote! {
                owner = endpoint;
                #[option(
                    env(var = "AIPERF_STREAM_RATE", type_hint = "f64", apply = crate::config_env::apply_stream_rate, fallback),
                    cli(long = "stream-rate", help = "Stream rate"),
                    yaml(canonical = "stream_rate"),
                    absence = grouped(lower_cli_streams), validate = accept, auto = forbidden,
                    samples(cli_valid = ["1.5", "2.5"], cli_invalid = ["bad"], yaml_valid = #yaml_valid, yaml_invalid = ["bad"]),
                )]
                stream_rate: f64;
            })
            .unwrap();
            expand(
                block,
                &syn::parse_quote!(::descriptor_owner::authoring),
                &syn::parse_quote!(::descriptor_owner::model),
                &syn::parse_quote!(::descriptor_owner::env::EnvError),
            )
            .map(|tokens| tokens.to_string())
        }
        let tokens = expand_with(quote!(["1.5", "2.5"])).expect("distinct fallback samples expand");
        assert!(tokens.contains("environment_fallback_yields_to_yaml_and_fills_omission"));
        assert!(!tokens.contains("environment_explicit_value_overrides_yaml_and_omission"));
        let error = expand_with(quote!(["1.5"])).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("fallback env options require two distinct `yaml_valid` samples"),
            "{error}"
        );
    }

    #[test]
    fn cli_only_env_switch_is_rejected() {
        let block = syn::parse2::<CanonicalOptionsBlock>(quote! {
            owner = endpoint;
            #[option(
                env(var = "AIPERF_STREAMING", type_hint = "bool", apply = crate::config_env::apply_streaming),
                cli(long = "streaming", help = "Streaming", shape = "switch"),
                absence = grouped(lower_cli_streams), validate = accept, auto = forbidden,
                samples(),
            )]
            streaming: bool;
        })
        .unwrap();
        let error = expand(
            block,
            &syn::parse_quote!(::descriptor_owner::authoring),
            &syn::parse_quote!(::descriptor_owner::model),
            &syn::parse_quote!(::descriptor_owner::env::EnvError),
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("env-bound switches require explicit value samples"),
            "{error}"
        );
    }
}

// ---------------------------------------------------------------------------
// Config-v2 decode-key enumeration
// ---------------------------------------------------------------------------

/// Derive the accepted-key enumeration for one Config-v2 decode type.
///
/// Mechanical metadata only, no behavior codegen: for each named field the
/// derive records the canonical accepted key (explicit `rename`, else the
/// container `rename_all` rule applied to the field name, else the field
/// name), any `alias` spellings, required-ness, and the innermost field type
/// after unwrapping `Option`/`Vec`/`Box`/`OneOrMany`/`ConfigBoolOr` and any
/// map levels. Tagged enums additionally record their tag key and per-variant
/// payloads. The registration lands in
/// `CONFIG_DECODE_STRUCTS` in the module named by the required
/// `#[config_decode_keys(owner = <path>)]` attribute. The owner module also
/// declares the metadata types; no manifest or package lookup is performed.
///
/// A two-stage capture struct instead declares
/// `#[config_decode(split_into(TypeA, TypeB))]`: the derive records no fields
/// (the raw capture map is not a closed key surface) and registers the split
/// targets so a walk enumerates each target's keys at the capture's
/// path. Split targets are named, not checked here; the walk fails closed on
/// an unregistered target.
///
/// Fail-closed limitations: generic types, tuple/unit structs, untagged
/// enums, and `#[serde(flatten)]` outside a `split_into` capture are rejected
/// at compile time because their key grammar cannot be enumerated
/// mechanically.
#[proc_macro_derive(ConfigDecodeKeys, attributes(serde, config_decode, config_decode_keys))]
pub fn config_decode_keys(item: TokenStream) -> TokenStream {
    let input = parse_macro_input!(item as DeriveInput);
    match expand_config_decode_keys(&input) {
        Ok(expanded) => expanded.into(),
        Err(error) => error.into_compile_error().into(),
    }
}

/// Serde attributes that participate in key enumeration.
#[derive(Default)]
struct DecodeSerdeAttrs {
    rename: Option<String>,
    rename_all: Option<String>,
    tag: Option<String>,
    aliases: Vec<String>,
    has_default: bool,
    skip: bool,
}

fn decode_serde_attrs(attrs: &[syn::Attribute]) -> Result<DecodeSerdeAttrs> {
    let mut parsed = DecodeSerdeAttrs::default();
    for attribute in attrs {
        if !attribute.path().is_ident("serde") {
            continue;
        }
        let metas = attribute.parse_args_with(Punctuated::<Meta, Token![,]>::parse_terminated)?;
        for meta in metas {
            match meta {
                Meta::NameValue(pair) if pair.path.is_ident("rename") => {
                    parsed.rename = Some(decode_lit_str(&pair.value, "rename")?);
                }
                Meta::NameValue(pair) if pair.path.is_ident("rename_all") => {
                    parsed.rename_all = Some(decode_lit_str(&pair.value, "rename_all")?);
                }
                Meta::NameValue(pair) if pair.path.is_ident("tag") => {
                    parsed.tag = Some(decode_lit_str(&pair.value, "tag")?);
                }
                Meta::NameValue(pair) if pair.path.is_ident("alias") => {
                    parsed.aliases.push(decode_lit_str(&pair.value, "alias")?);
                }
                Meta::NameValue(pair) if pair.path.is_ident("default") => {
                    parsed.has_default = true;
                    let _ = &pair;
                }
                Meta::Path(path) if path.is_ident("default") => parsed.has_default = true,
                Meta::Path(path) if path.is_ident("skip") => parsed.skip = true,
                Meta::Path(path)
                    if path.is_ident("deny_unknown_fields") || path.is_ident("untagged") => {}
                Meta::NameValue(pair)
                    if pair.path.is_ident("deserialize_with")
                        || pair.path.is_ident("serialize_with")
                        || pair.path.is_ident("with")
                        || pair.path.is_ident("bound") => {}
                Meta::Path(path)
                    if path.is_ident("deserialize_with")
                        || path.is_ident("serialize_with")
                        || path.is_ident("with")
                        || path.is_ident("bound") => {}
                other => {
                    return Err(syn::Error::new_spanned(
                        other,
                        "ConfigDecodeKeys: unsupported serde attribute; extend the derive \
                         deliberately so key enumeration stays honest",
                    ));
                }
            }
        }
    }
    Ok(parsed)
}

fn decode_lit_str(expression: &Expr, name: &str) -> Result<String> {
    match expression {
        Expr::Lit(ExprLit {
            lit: Lit::Str(value),
            ..
        }) => Ok(value.value()),
        other => Err(syn::Error::new_spanned(
            other,
            format!("ConfigDecodeKeys: serde `{name}` expects a string literal"),
        )),
    }
}

/// Parse the container's `#[config_decode(split_into(TypeA, TypeB, ...))]`
/// two-stage capture declaration into the split target type names.
fn decode_split_into(attrs: &[syn::Attribute]) -> Result<Vec<String>> {
    let mut targets = Vec::new();
    for attribute in attrs {
        if !attribute.path().is_ident("config_decode") {
            continue;
        }
        attribute.parse_nested_meta(|meta| {
            if !meta.path.is_ident("split_into") {
                return Err(meta.error(
                    "ConfigDecodeKeys: unsupported `config_decode` argument; expected \
                     `split_into(TypeA, ...)`",
                ));
            }
            let content;
            syn::parenthesized!(content in meta.input);
            let idents = Punctuated::<Ident, Token![,]>::parse_terminated(&content)?;
            if idents.is_empty() {
                return Err(meta.error(
                    "ConfigDecodeKeys: `split_into` names at least one split target decode type",
                ));
            }
            for ident in idents {
                targets.push(ident.to_string());
            }
            Ok(())
        })?;
    }
    Ok(targets)
}

/// The key-grammar shape of one decoded field.
struct DecodeFieldMeta {
    key: String,
    aliases: Vec<String>,
    value_type: String,
    /// `leaf` | `open` | `map_of`
    shape: &'static str,
    list: bool,
    map_depth: u8,
    bool_or: bool,
    required: bool,
}

fn first_generic_type(segment: &syn::PathSegment, wrapper: &str) -> Result<Type> {
    let PathArguments::AngleBracketed(arguments) = &segment.arguments else {
        return Err(syn::Error::new_spanned(
            segment,
            format!("ConfigDecodeKeys: `{wrapper}` requires a type argument"),
        ));
    };
    match arguments.args.first() {
        Some(GenericArgument::Type(inner)) => Ok(inner.clone()),
        _ => Err(syn::Error::new_spanned(
            segment,
            format!("ConfigDecodeKeys: `{wrapper}` requires a type argument"),
        )),
    }
}

fn second_generic_type(segment: &syn::PathSegment, wrapper: &str) -> Result<Type> {
    let PathArguments::AngleBracketed(arguments) = &segment.arguments else {
        return Err(syn::Error::new_spanned(
            segment,
            format!("ConfigDecodeKeys: `{wrapper}` requires key and value type arguments"),
        ));
    };
    match arguments.args.iter().nth(1) {
        Some(GenericArgument::Type(inner)) => Ok(inner.clone()),
        _ => Err(syn::Error::new_spanned(
            segment,
            format!("ConfigDecodeKeys: `{wrapper}` requires key and value type arguments"),
        )),
    }
}

fn analyze_decode_field_type(
    field_type: &Type,
) -> Result<(String, &'static str, bool, u8, bool, bool)> {
    let mut list = false;
    let mut map_depth: u8 = 0;
    let mut bool_or = false;
    let mut option = false;
    let mut current = field_type.clone();
    let value_type = loop {
        let Type::Path(type_path) = &current else {
            return Err(syn::Error::new_spanned(
                &current,
                "ConfigDecodeKeys: only plain path field types are supported",
            ));
        };
        let Some(segment) = type_path.path.segments.last() else {
            return Err(syn::Error::new_spanned(
                &current,
                "ConfigDecodeKeys: only plain path field types are supported",
            ));
        };
        let ident = segment.ident.to_string();
        match ident.as_str() {
            "Option" => {
                option = true;
                current = first_generic_type(segment, "Option")?;
            }
            "Vec" => {
                list = true;
                current = first_generic_type(segment, "Vec")?;
            }
            "Box" => {
                current = first_generic_type(segment, "Box")?;
            }
            "OneOrMany" => {
                list = true;
                current = first_generic_type(segment, "OneOrMany")?;
            }
            "ConfigBoolOr" => {
                bool_or = true;
                current = first_generic_type(segment, "ConfigBoolOr")?;
            }
            "BTreeMap" | "HashMap" | "Map" => {
                map_depth = map_depth.checked_add(1).ok_or_else(|| {
                    syn::Error::new_spanned(segment, "ConfigDecodeKeys: map depth overflow")
                })?;
                current = second_generic_type(segment, &ident)?;
            }
            // `aiperf_core::model::exchange::headers::HeaderList`: an insertion-ordered
            // `name -> String` map, decoded as an open string bag.
            "HeaderList" => {
                map_depth = map_depth.checked_add(1).ok_or_else(|| {
                    syn::Error::new_spanned(segment, "ConfigDecodeKeys: map depth overflow")
                })?;
                break "String".to_owned();
            }
            _ => {
                break ident;
            }
        }
    };
    // Open bags end recursion: an opaque `Value` payload, or a map whose
    // terminal value is a scalar/`Value` rather than a closed decode struct.
    let open = value_type == "Value"
        || (map_depth > 0
            && matches!(
                value_type.as_str(),
                "String" | "bool" | "i64" | "u64" | "u32" | "usize" | "f64" | "PathBuf"
            ));
    let shape: &'static str = if open {
        "open"
    } else if map_depth > 0 {
        "map_of"
    } else {
        "leaf"
    };
    Ok((value_type, shape, list, map_depth, bool_or, option))
}

/// Apply a serde `rename_all` rule to a snake_case field identifier.
fn field_rename_rule(rule: &str, name: &str) -> Result<String> {
    match rule {
        "lowercase" | "snake_case" => Ok(name.to_owned()),
        "UPPERCASE" | "SCREAMING_SNAKE_CASE" => Ok(name.to_uppercase()),
        "camelCase" => Ok(snake_words_to_camel(name, false)),
        "PascalCase" => Ok(snake_words_to_camel(name, true)),
        "kebab-case" => Ok(name.replace('_', "-")),
        "SCREAMING-KEBAB-CASE" => Ok(name.replace('_', "-").to_uppercase()),
        other => Err(syn::Error::new(
            proc_macro2::Span::call_site(),
            format!("ConfigDecodeKeys: unsupported serde rename_all rule `{other}`"),
        )),
    }
}

fn snake_words_to_camel(name: &str, capitalize_first: bool) -> String {
    let mut out = String::new();
    for (index, word) in name.split('_').enumerate() {
        if index == 0 && !capitalize_first {
            out.push_str(word);
        } else {
            let mut chars = word.chars();
            if let Some(first) = chars.next() {
                out.extend(first.to_uppercase());
                out.push_str(chars.as_str());
            }
        }
    }
    out
}

/// Apply a serde `rename_all` rule to a PascalCase variant identifier.
fn variant_rename_rule(rule: &str, name: &str) -> Result<String> {
    let mut words: Vec<String> = Vec::new();
    let mut current = String::new();
    let chars: Vec<char> = name.chars().collect();
    for (index, ch) in chars.iter().enumerate() {
        let boundary = ch.is_uppercase()
            && index > 0
            && (chars[index - 1].is_lowercase()
                || chars[index - 1].is_ascii_digit()
                || (chars[index - 1].is_uppercase()
                    && chars.get(index + 1).is_some_and(|next| next.is_lowercase())));
        if boundary {
            words.push(std::mem::take(&mut current));
        }
        current.push(*ch);
    }
    if !current.is_empty() {
        words.push(current);
    }
    let lowered: Vec<String> = words.iter().map(|word| word.to_lowercase()).collect();
    match rule {
        "lowercase" => Ok(lowered.concat()),
        "UPPERCASE" => Ok(lowered.concat().to_uppercase()),
        "snake_case" => Ok(lowered.join("_")),
        "SCREAMING_SNAKE_CASE" => Ok(lowered.join("_").to_uppercase()),
        "kebab-case" => Ok(lowered.join("-")),
        "SCREAMING-KEBAB-CASE" => Ok(lowered.join("-").to_uppercase()),
        "camelCase" => Ok(lowered
            .iter()
            .enumerate()
            .map(|(index, word)| {
                if index == 0 {
                    word.clone()
                } else {
                    let mut chars = word.chars();
                    match chars.next() {
                        Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
                        None => String::new(),
                    }
                }
            })
            .collect()),
        "PascalCase" => Ok(lowered
            .iter()
            .map(|word| {
                let mut chars = word.chars();
                match chars.next() {
                    Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
                    None => String::new(),
                }
            })
            .collect()),
        other => Err(syn::Error::new(
            proc_macro2::Span::call_site(),
            format!("ConfigDecodeKeys: unsupported serde rename_all rule `{other}`"),
        )),
    }
}

fn decode_field_meta(
    field: &syn::Field,
    container_rename_all: Option<&str>,
) -> Result<Option<DecodeFieldMeta>> {
    let attrs = decode_serde_attrs(&field.attrs)?;
    if attrs.skip {
        return Ok(None);
    }
    let ident = field.ident.clone().ok_or_else(|| {
        syn::Error::new_spanned(field, "ConfigDecodeKeys: only named fields are supported")
    })?;
    let key = match attrs.rename {
        Some(rename) => rename,
        None => match container_rename_all {
            Some(rule) => field_rename_rule(rule, &ident.to_string())?,
            None => ident.to_string(),
        },
    };
    let (value_type, shape, list, map_depth, bool_or, option) =
        analyze_decode_field_type(&field.ty)?;
    Ok(Some(DecodeFieldMeta {
        key,
        aliases: attrs.aliases,
        value_type,
        shape,
        list,
        map_depth,
        bool_or,
        required: !attrs.has_default && !option,
    }))
}

fn decode_field_tokens(
    owner: &syn::Path,
    fields: &[DecodeFieldMeta],
) -> Vec<proc_macro2::TokenStream> {
    fields
        .iter()
        .map(|field| {
            let key = &field.key;
            let aliases = field.aliases.iter();
            let value_type = &field.value_type;
            let shape = match field.shape {
                "open" => quote!(#owner::ConfigDecodeShape::Open),
                "map_of" => quote!(#owner::ConfigDecodeShape::MapOf),
                _ => quote!(#owner::ConfigDecodeShape::Leaf),
            };
            let list = field.list;
            let map_depth = field.map_depth;
            let bool_or = field.bool_or;
            let required = field.required;
            quote! {
                #owner::ConfigDecodeField {
                    key: #key,
                    aliases: &[#(#aliases),*],
                    value_type: #value_type,
                    shape: #shape,
                    list: #list,
                    map_depth: #map_depth,
                    bool_or: #bool_or,
                    required: #required,
                }
            }
        })
        .collect()
}

fn expand_config_decode_keys(input: &DeriveInput) -> Result<proc_macro2::TokenStream> {
    if !input.generics.params.is_empty() {
        return Err(syn::Error::new_spanned(
            &input.generics,
            "ConfigDecodeKeys: generic decode types cannot be enumerated mechanically",
        ));
    }
    let ident = &input.ident;
    let type_name = ident.to_string();
    let owner = decode_keys_owner(&input.attrs)?;
    let container = decode_serde_attrs(&input.attrs)?;
    let split_into = decode_split_into(&input.attrs)?;
    let registration_name = format_ident!("__CONFIG_DECODE_KEYS");
    let cfg_attributes: Vec<&syn::Attribute> = input
        .attrs
        .iter()
        .filter(|attribute| attribute.path().is_ident("cfg"))
        .collect();

    let (fields, tag) = if !split_into.is_empty() {
        // A two-stage capture declares split targets instead of fields: its
        // own fields are the raw capture map, not a closed key surface, so
        // field analysis (and its `flatten` rejection) is skipped entirely.
        if !matches!(input.data, Data::Struct(_)) {
            return Err(syn::Error::new_spanned(
                ident,
                "ConfigDecodeKeys: `split_into` applies to two-stage capture structs, \
                 not enums or unions",
            ));
        }
        (quote!(&[]), quote!(::core::option::Option::None))
    } else {
        match &input.data {
            Data::Struct(data) => match &data.fields {
                Fields::Named(named) => {
                    let mut metas = Vec::new();
                    for field in &named.named {
                        if let Some(meta) =
                            decode_field_meta(field, container.rename_all.as_deref())?
                        {
                            metas.push(meta);
                        }
                    }
                    let tokens = decode_field_tokens(&owner, &metas);
                    (
                        quote!(&[#(#tokens),*]),
                        quote!(::core::option::Option::None),
                    )
                }
                _ => {
                    return Err(syn::Error::new_spanned(
                        ident,
                        "ConfigDecodeKeys: only structs with named fields are supported",
                    ));
                }
            },
            Data::Enum(data) => {
                let tag_key = container.tag.clone().ok_or_else(|| {
                    syn::Error::new_spanned(
                        ident,
                        "ConfigDecodeKeys: only tagged enums (`#[serde(tag = ...)]`) are \
                     supported; untagged unions stay opaque leaves",
                    )
                })?;
                let mut variants = Vec::new();
                for variant in &data.variants {
                    let variant_attrs = decode_serde_attrs(&variant.attrs)?;
                    if variant_attrs.skip {
                        continue;
                    }
                    let tag_value = match variant_attrs.rename {
                        Some(rename) => rename,
                        None => match container.rename_all.as_deref() {
                            Some(rule) => variant_rename_rule(rule, &variant.ident.to_string())?,
                            None => variant.ident.to_string(),
                        },
                    };
                    let (payload, fields) = match &variant.fields {
                        Fields::Unit => (String::new(), Vec::new()),
                        Fields::Unnamed(unnamed) if unnamed.unnamed.len() == 1 => {
                            let field = unnamed
                                .unnamed
                                .first()
                                .expect("length checked one element ago");
                            let (value_type, _, _, _, _, _) = analyze_decode_field_type(&field.ty)?;
                            (value_type, Vec::new())
                        }
                        Fields::Named(named) => {
                            let mut metas = Vec::new();
                            for field in &named.named {
                                if let Some(meta) =
                                    decode_field_meta(field, variant_attrs.rename_all.as_deref())?
                                {
                                    metas.push(meta);
                                }
                            }
                            (String::new(), metas)
                        }
                        _ => {
                            return Err(syn::Error::new_spanned(
                                &variant.ident,
                                "ConfigDecodeKeys: enum variants must be unit, single-field \
                             newtypes, or struct variants",
                            ));
                        }
                    };
                    let field_tokens = decode_field_tokens(&owner, &fields);
                    variants.push(quote! {
                        #owner::ConfigDecodeVariant {
                            tag_value: #tag_value,
                            payload: #payload,
                            fields: &[#(#field_tokens),*],
                        }
                    });
                }
                (
                    quote!(&[]),
                    quote! {
                        ::core::option::Option::Some(#owner::ConfigDecodeTag {
                            key: #tag_key,
                            variants: &[#(#variants),*],
                        })
                    },
                )
            }
            Data::Union(_) => {
                return Err(syn::Error::new_spanned(
                    ident,
                    "ConfigDecodeKeys: unions are not supported",
                ));
            }
        }
    };

    Ok(quote! {
        const _: () = {
            #(#cfg_attributes)*
            #[::linkme::distributed_slice(#owner::CONFIG_DECODE_STRUCTS)]
            static #registration_name: #owner::ConfigDecodeStruct =
                #owner::ConfigDecodeStruct {
                    type_name: #type_name,
                    fields: #fields,
                    tag: #tag,
                    split_into: &[#(#split_into),*],
                };
        };
    })
}

fn decode_keys_owner(attrs: &[syn::Attribute]) -> Result<syn::Path> {
    let mut owner = None;
    for attr in attrs
        .iter()
        .filter(|attr| attr.path().is_ident("config_decode_keys"))
    {
        attr.parse_nested_meta(|meta| {
            if !meta.path.is_ident("owner") {
                return Err(meta.error("ConfigDecodeKeys: expected `owner = <path>`"));
            }
            if owner.is_some() {
                return Err(meta.error("ConfigDecodeKeys: duplicate owner"));
            }
            owner = Some(meta.value()?.parse()?);
            Ok(())
        })?;
    }
    owner.ok_or_else(|| {
        syn::Error::new(
            proc_macro2::Span::call_site(),
            "ConfigDecodeKeys: required `#[config_decode_keys(owner = <path>)]`",
        )
    })
}
