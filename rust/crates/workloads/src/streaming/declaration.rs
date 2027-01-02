// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Link-time declarations for compiled streaming factories.
//!
//! Each factory category keeps its own typed slice. Linked declarations are
//! inert until an application selects one of the explicit bundle handles.

use std::any::TypeId;
use std::sync::Arc;

use aiperf_core::registry::registry_id::RegistryId;
use anyhow::{Result, anyhow};
use linkme::distributed_slice;

use crate::streaming::action::StreamingActionSinkFactory;
use crate::streaming::format::StreamingDatasetFormatFactory;
use crate::streaming::session::StreamingSessionProgramFactory;
use crate::streaming::source::StreamingDatasetSourceFactory;

/// Stable source location used to order linked declarations deterministically.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct DeclarationOrigin {
    /// Module that declared the factory.
    pub module: &'static str,
    /// Source line of the declaration.
    pub line: u32,
    /// Source column of the declaration.
    pub column: u32,
    /// Concrete implementation named by the declaration.
    pub implementation: &'static str,
}

/// Application registry accepted by streaming declaration composition.
pub trait StreamingRegistrySink {
    /// Register one streaming source factory.
    fn register_stream_source(
        &mut self,
        factory: Arc<dyn StreamingDatasetSourceFactory>,
    ) -> Result<()>;

    /// Register one streaming format factory.
    fn register_stream_format(
        &mut self,
        factory: Arc<dyn StreamingDatasetFormatFactory>,
    ) -> Result<()>;

    /// Register one streaming session-program factory.
    fn register_stream_session_program(
        &mut self,
        factory: Arc<dyn StreamingSessionProgramFactory>,
    ) -> Result<()>;

    /// Register one streaming action-sink factory.
    fn register_stream_action_sink(
        &mut self,
        factory: Arc<dyn StreamingActionSinkFactory>,
    ) -> Result<()>;
}

/// One statically linked streaming source declaration.
pub struct StreamingSourceRegistration {
    /// Explicit package bundle that owns this declaration.
    pub bundle_type_id: fn() -> TypeId,
    /// Stable declaration location.
    pub origin: DeclarationOrigin,
    /// Canonical source identifier.
    pub id: &'static str,
    /// Fresh typed factory constructor.
    pub factory: fn() -> Arc<dyn StreamingDatasetSourceFactory>,
}

/// One statically linked streaming format declaration.
pub struct StreamingFormatRegistration {
    /// Explicit package bundle that owns this declaration.
    pub bundle_type_id: fn() -> TypeId,
    /// Stable declaration location.
    pub origin: DeclarationOrigin,
    /// Canonical format identifier.
    pub id: &'static str,
    /// Fresh typed factory constructor.
    pub factory: fn() -> Arc<dyn StreamingDatasetFormatFactory>,
}

/// One statically linked streaming session-program declaration.
pub struct StreamingSessionProgramRegistration {
    /// Explicit package bundle that owns this declaration.
    pub bundle_type_id: fn() -> TypeId,
    /// Stable declaration location.
    pub origin: DeclarationOrigin,
    /// Canonical session-program identifier.
    pub id: &'static str,
    /// Fresh typed factory constructor.
    pub factory: fn() -> Arc<dyn StreamingSessionProgramFactory>,
}

/// One statically linked streaming action-sink declaration.
pub struct StreamingActionSinkRegistration {
    /// Explicit package bundle that owns this declaration.
    pub bundle_type_id: fn() -> TypeId,
    /// Stable declaration location.
    pub origin: DeclarationOrigin,
    /// Canonical action-sink identifier.
    pub id: &'static str,
    /// Fresh typed factory constructor.
    pub factory: fn() -> Arc<dyn StreamingActionSinkFactory>,
}

/// Linked streaming source declarations.
#[distributed_slice]
pub static STREAMING_SOURCE_REGISTRATIONS: [StreamingSourceRegistration];

/// Linked streaming format declarations.
#[distributed_slice]
pub static STREAMING_FORMAT_REGISTRATIONS: [StreamingFormatRegistration];

/// Linked streaming session-program declarations.
#[distributed_slice]
pub static STREAMING_SESSION_PROGRAM_REGISTRATIONS: [StreamingSessionProgramRegistration];

/// Linked streaming action-sink declarations.
#[distributed_slice]
pub static STREAMING_ACTION_SINK_REGISTRATIONS: [StreamingActionSinkRegistration];

#[derive(Clone, Copy, Debug, Default)]
pub struct BuiltinStreamingSources;

#[derive(Clone, Copy, Debug, Default)]
pub struct BuiltinStreamingFormats;

#[derive(Clone, Copy, Debug, Default)]
pub struct BuiltinStreamingSessionPrograms;

#[derive(Clone, Copy, Debug, Default)]
pub struct BuiltinStreamingActionSinks;

struct BuiltinStreamingSourcesBundle;
struct BuiltinStreamingFormatsBundle;
struct BuiltinStreamingSessionProgramsBundle;
struct BuiltinStreamingActionSinksBundle;

/// Return the private bundle identity selected by [`BuiltinStreamingSources`].
pub fn builtin_streaming_sources_bundle_type_id() -> TypeId {
    TypeId::of::<BuiltinStreamingSourcesBundle>()
}

/// Return the private bundle identity selected by [`BuiltinStreamingFormats`].
pub fn builtin_streaming_formats_bundle_type_id() -> TypeId {
    TypeId::of::<BuiltinStreamingFormatsBundle>()
}

/// Return the private bundle identity selected by [`BuiltinStreamingSessionPrograms`].
pub fn builtin_streaming_session_programs_bundle_type_id() -> TypeId {
    TypeId::of::<BuiltinStreamingSessionProgramsBundle>()
}

/// Return the private bundle identity selected by [`BuiltinStreamingActionSinks`].
pub fn builtin_streaming_action_sinks_bundle_type_id() -> TypeId {
    TypeId::of::<BuiltinStreamingActionSinksBundle>()
}

impl BuiltinStreamingSources {
    /// Apply selected source declarations transactionally.
    pub fn apply<S: StreamingRegistrySink + Clone>(sink: &mut S) -> Result<()> {
        apply_source_declarations(
            sink,
            builtin_streaming_sources_bundle_type_id(),
            &STREAMING_SOURCE_REGISTRATIONS,
        )
    }
}

impl BuiltinStreamingFormats {
    /// Apply selected format declarations transactionally.
    pub fn apply<S: StreamingRegistrySink + Clone>(sink: &mut S) -> Result<()> {
        apply_format_declarations(
            sink,
            builtin_streaming_formats_bundle_type_id(),
            &STREAMING_FORMAT_REGISTRATIONS,
        )
    }
}

impl BuiltinStreamingSessionPrograms {
    /// Apply selected session-program declarations transactionally.
    pub fn apply<S: StreamingRegistrySink + Clone>(sink: &mut S) -> Result<()> {
        apply_session_program_declarations(
            sink,
            builtin_streaming_session_programs_bundle_type_id(),
            &STREAMING_SESSION_PROGRAM_REGISTRATIONS,
        )
    }
}

impl BuiltinStreamingActionSinks {
    /// Apply selected action-sink declarations transactionally.
    pub fn apply<S: StreamingRegistrySink + Clone>(sink: &mut S) -> Result<()> {
        apply_action_sink_declarations(
            sink,
            builtin_streaming_action_sinks_bundle_type_id(),
            &STREAMING_ACTION_SINK_REGISTRATIONS,
        )
    }
}

trait NamedDeclaration {
    fn bundle_type_id(&self) -> TypeId;
    fn origin(&self) -> DeclarationOrigin;
    fn id(&self) -> &'static str;
}

macro_rules! named_declaration {
    ($record:ty) => {
        impl NamedDeclaration for $record {
            fn bundle_type_id(&self) -> TypeId {
                (self.bundle_type_id)()
            }

            fn origin(&self) -> DeclarationOrigin {
                self.origin
            }

            fn id(&self) -> &'static str {
                self.id
            }
        }
    };
}

named_declaration!(StreamingSourceRegistration);
named_declaration!(StreamingFormatRegistration);
named_declaration!(StreamingSessionProgramRegistration);
named_declaration!(StreamingActionSinkRegistration);

fn selected_declarations<'a, T: NamedDeclaration>(
    category: &str,
    bundle_type_id: TypeId,
    registrations: &'a [T],
) -> Result<Vec<&'a T>> {
    let mut selected = registrations
        .iter()
        .filter(|registration| registration.bundle_type_id() == bundle_type_id)
        .collect::<Vec<_>>();
    selected.sort_by_key(|registration| {
        (
            RegistryId::new(registration.id())
                .map(|id| id.to_string())
                .unwrap_or_default(),
            registration.origin(),
        )
    });

    let mut previous = None;
    for registration in &selected {
        let id = RegistryId::new(registration.id()).map_err(|_| {
            anyhow!(
                "{category} declaration at {}:{}:{} for {} has an empty identifier",
                registration.origin().module,
                registration.origin().line,
                registration.origin().column,
                registration.origin().implementation,
            )
        })?;
        if previous.as_ref() == Some(&id) {
            return Err(anyhow!(
                "duplicate {category} declaration identifier {id:?}"
            ));
        }
        previous = Some(id);
    }
    Ok(selected)
}

/// Apply explicit source declarations transactionally.
pub fn apply_source_declarations<S: StreamingRegistrySink + Clone>(
    sink: &mut S,
    bundle_type_id: TypeId,
    registrations: &[StreamingSourceRegistration],
) -> Result<()> {
    let declarations = selected_declarations("streaming source", bundle_type_id, registrations)?;
    let mut staged = sink.clone();
    for declaration in declarations {
        register_declared_source(&mut staged, declaration.id, (declaration.factory)())?;
    }
    *sink = staged;
    Ok(())
}

/// Apply explicit format declarations transactionally.
pub fn apply_format_declarations<S: StreamingRegistrySink + Clone>(
    sink: &mut S,
    bundle_type_id: TypeId,
    registrations: &[StreamingFormatRegistration],
) -> Result<()> {
    let declarations = selected_declarations("streaming format", bundle_type_id, registrations)?;
    let mut staged = sink.clone();
    for declaration in declarations {
        register_declared_format(&mut staged, declaration.id, (declaration.factory)())?;
    }
    *sink = staged;
    Ok(())
}

/// Apply explicit session-program declarations transactionally.
pub fn apply_session_program_declarations<S: StreamingRegistrySink + Clone>(
    sink: &mut S,
    bundle_type_id: TypeId,
    registrations: &[StreamingSessionProgramRegistration],
) -> Result<()> {
    let declarations =
        selected_declarations("streaming session program", bundle_type_id, registrations)?;
    let mut staged = sink.clone();
    for declaration in declarations {
        register_declared_session_program(&mut staged, declaration.id, (declaration.factory)())?;
    }
    *sink = staged;
    Ok(())
}

/// Apply explicit action-sink declarations transactionally.
pub fn apply_action_sink_declarations<S: StreamingRegistrySink + Clone>(
    sink: &mut S,
    bundle_type_id: TypeId,
    registrations: &[StreamingActionSinkRegistration],
) -> Result<()> {
    let declarations =
        selected_declarations("streaming action sink", bundle_type_id, registrations)?;
    let mut staged = sink.clone();
    for declaration in declarations {
        register_declared_action_sink(&mut staged, declaration.id, (declaration.factory)())?;
    }
    *sink = staged;
    Ok(())
}

/// Validate a declared source identifier and register its fresh factory.
pub fn register_declared_source(
    sink: &mut dyn StreamingRegistrySink,
    declared_id: &str,
    factory: Arc<dyn StreamingDatasetSourceFactory>,
) -> Result<()> {
    register_declared(
        "streaming source",
        declared_id,
        factory.descriptor().id,
        || sink.register_stream_source(factory),
    )
}

/// Validate a declared format identifier and register its fresh factory.
pub fn register_declared_format(
    sink: &mut dyn StreamingRegistrySink,
    declared_id: &str,
    factory: Arc<dyn StreamingDatasetFormatFactory>,
) -> Result<()> {
    register_declared(
        "streaming format",
        declared_id,
        factory.descriptor().id,
        || sink.register_stream_format(factory),
    )
}

/// Validate a declared session-program identifier and register its fresh factory.
pub fn register_declared_session_program(
    sink: &mut dyn StreamingRegistrySink,
    declared_id: &str,
    factory: Arc<dyn StreamingSessionProgramFactory>,
) -> Result<()> {
    register_declared(
        "streaming session program",
        declared_id,
        factory.descriptor().id,
        || sink.register_stream_session_program(factory),
    )
}

/// Validate a declared action-sink identifier and register its fresh factory.
pub fn register_declared_action_sink(
    sink: &mut dyn StreamingRegistrySink,
    declared_id: &str,
    factory: Arc<dyn StreamingActionSinkFactory>,
) -> Result<()> {
    register_declared(
        "streaming action sink",
        declared_id,
        factory.descriptor().id,
        || sink.register_stream_action_sink(factory),
    )
}

fn register_declared(
    category: &str,
    declared_id: &str,
    factory_id: &str,
    register: impl FnOnce() -> Result<()>,
) -> Result<()> {
    let declared = RegistryId::new(declared_id)
        .map_err(|_| anyhow!("{category} declaration has an empty identifier"))?;
    let actual = RegistryId::new(factory_id)
        .map_err(|_| anyhow!("{category} factory has an empty identifier"))?;
    if declared != actual {
        return Err(anyhow!(
            "declared {category} ID {declared_id:?} does not match constructed factory ID {factory_id:?}"
        ));
    }
    register()
}
