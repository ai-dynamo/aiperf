// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Static sampler registration declarations and bundle application, plus the
//! declaration origin shared with the dataset-format declarations.

use std::any::TypeId;
use std::collections::BTreeMap;

use aiperf_core::registry::registry_id::RegistryId;
use aiperf_core::registry::registry_id::normalize_ident;
use linkme::distributed_slice;

use crate::dataset::SamplerRegistry;
use crate::dataset::error::{DatasetError, Result};

/// Stable source location for one declarative registration.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct DeclarationOrigin {
    /// Module containing the declaration.
    pub module: &'static str,
    /// Concrete implementation type named by the declaration.
    pub implementation: &'static str,
}

/// One static sampler factory declaration.
pub struct SamplerRegistration {
    /// Private package-bundle marker selected by the application.
    pub bundle_type_id: fn() -> TypeId,
    /// Declaration source used for deterministic ordering and diagnostics.
    pub origin: DeclarationOrigin,
    /// Stable declared sampler name.
    pub id: &'static str,
    /// Construct and register the sampler factory.
    pub register: fn(&mut SamplerRegistry) -> Result<()>,
}

/// Static sampler declarations linked into this executable.
#[distributed_slice]
pub static SAMPLER_REGISTRATIONS: [SamplerRegistration];

/// Register one [`SamplerRegistration`] literal into [`SAMPLER_REGISTRATIONS`].
///
/// The registering crate depends on `aiperf-core` and `linkme` directly.
#[macro_export]
macro_rules! register_sampler {
    ($value:expr $(,)?) => {
        ::aiperf_core::register! {
            slice: $crate::dataset::SAMPLER_REGISTRATIONS,
            ty: $crate::dataset::SamplerRegistration,
            value: $value
        }
    };
}

/// Register one
/// [`DatasetFormatRegistrationDeclaration`](crate::dataset::loaders::DatasetFormatRegistrationDeclaration)
/// literal into
/// [`DATASET_FORMAT_REGISTRATIONS`](crate::dataset::loaders::DATASET_FORMAT_REGISTRATIONS).
///
/// The registering crate depends on `aiperf-core` and `linkme` directly, and
/// exports a `pub fn link()` anchor that composition roots call so the linker
/// keeps the crate's registrations.
#[macro_export]
macro_rules! register_dataset_format {
    ($value:expr $(,)?) => {
        ::aiperf_core::register! {
            slice: $crate::dataset::loaders::DATASET_FORMAT_REGISTRATIONS,
            ty: $crate::dataset::loaders::DatasetFormatRegistrationDeclaration,
            value: $value
        }
    };
}

/// Apply sampler declarations owned by one explicit package bundle.
pub fn apply_sampler_bundle<M: 'static>(registry: &mut SamplerRegistry) -> Result<()> {
    apply_sampler_declarations(registry, TypeId::of::<M>(), &SAMPLER_REGISTRATIONS)
}

fn apply_sampler_declarations(
    registry: &mut SamplerRegistry,
    bundle_type_id: TypeId,
    registrations: &[SamplerRegistration],
) -> Result<()> {
    let mut declarations = registrations
        .iter()
        .filter(|declaration| (declaration.bundle_type_id)() == bundle_type_id)
        .collect::<Vec<_>>();
    declarations.sort_by_key(|declaration| (declaration_id(declaration.id), declaration.origin));
    validate_sampler_declarations(&declarations)?;

    let mut staged = registry.clone();
    for declaration in declarations {
        (declaration.register)(&mut staged)?;
    }
    *registry = staged;
    Ok(())
}

fn declaration_id(id: &str) -> String {
    normalize_ident(id)
}

fn validate_sampler_declarations(declarations: &[&SamplerRegistration]) -> Result<()> {
    let mut names = BTreeMap::new();
    for declaration in declarations {
        let id = RegistryId::new(declaration.id).map_err(|_| {
            DatasetError::Validation(format!(
                "sampler declaration at {} for {} has an empty ID",
                declaration.origin.module, declaration.origin.implementation
            ))
        })?;
        if let Some(existing) = names.insert(id.clone(), declaration.origin) {
            return Err(DatasetError::Validation(format!(
                "duplicate sampler declaration {id:?}: {} ({}) and {} ({})",
                existing.module,
                existing.implementation,
                declaration.origin.module,
                declaration.origin.implementation,
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::any::TypeId;

    use super::{DeclarationOrigin, SamplerRegistration, apply_sampler_declarations};
    use crate::dataset::{DatasetError, Result, SamplerFactory, SamplerRegistry};

    struct SelectedSamplers;
    struct UnselectedSamplers;

    fn selected_samplers() -> TypeId {
        TypeId::of::<SelectedSamplers>()
    }

    fn unselected_samplers() -> TypeId {
        TypeId::of::<UnselectedSamplers>()
    }

    #[derive(Clone)]
    struct NamedSamplerFactory(&'static str);

    impl SamplerFactory for NamedSamplerFactory {
        fn name(&self) -> &str {
            self.0
        }

        fn create(
            &self,
            _view: &crate::dataset::runtime_dataset::ResidentDatasetView,
            _root: aiperf_core::rng::RngRoot,
        ) -> Result<Box<dyn crate::dataset::Sampler>> {
            Err(DatasetError::Validation("not used by this test".into()))
        }
    }

    fn register_gamma(registry: &mut SamplerRegistry) -> Result<()> {
        registry.register_declared("gamma", NamedSamplerFactory("gamma"))
    }

    fn register_delta(registry: &mut SamplerRegistry) -> Result<()> {
        registry.register_declared("delta", NamedSamplerFactory("delta"))
    }

    fn register_conflicting_gamma(registry: &mut SamplerRegistry) -> Result<()> {
        registry.register_declared("gamma", NamedSamplerFactory("gamma"))
    }

    fn fail_sampler_registration(_registry: &mut SamplerRegistry) -> Result<()> {
        Err(DatasetError::Validation(
            "sampler constructor failed".into(),
        ))
    }

    fn sampler_declaration(
        id: &'static str,
        register: fn(&mut SamplerRegistry) -> Result<()>,
    ) -> SamplerRegistration {
        SamplerRegistration {
            bundle_type_id: selected_samplers,
            origin: DeclarationOrigin {
                module: "declaration::tests",
                implementation: id,
            },
            id,
            register,
        }
    }

    #[test]
    fn sampler_declarations_validate_collisions_before_mutation() {
        let mut registry = SamplerRegistry::new();
        registry.register(NamedSamplerFactory("manual")).unwrap();
        let declarations = [
            sampler_declaration("gamma-sampler", register_gamma),
            sampler_declaration("gamma_sampler", register_delta),
        ];

        let error = apply_sampler_declarations(
            &mut registry,
            TypeId::of::<SelectedSamplers>(),
            &declarations,
        )
        .unwrap_err();
        assert!(error.to_string().contains("duplicate sampler declaration"));
        assert_eq!(registry.names(), ["manual"]);

        let mismatch = SamplerRegistry::new()
            .register_declared("declared", NamedSamplerFactory("implementation"))
            .unwrap_err();
        assert!(mismatch.to_string().contains("does not match registration"));
        let mut registry = SamplerRegistry::new();
        let declarations = [
            sampler_declaration("gamma", register_gamma),
            SamplerRegistration {
                bundle_type_id: unselected_samplers,
                origin: DeclarationOrigin {
                    module: "declaration::tests",
                    implementation: "unselected",
                },
                id: "unselected",
                register: register_delta,
            },
            sampler_declaration("failure", fail_sampler_registration),
        ];

        let error = apply_sampler_declarations(
            &mut registry,
            TypeId::of::<SelectedSamplers>(),
            &declarations,
        )
        .unwrap_err();
        assert!(error.to_string().contains("sampler constructor failed"));
        assert_eq!(registry.names(), Vec::<&str>::new());

        apply_sampler_declarations(
            &mut registry,
            TypeId::of::<SelectedSamplers>(),
            &declarations[..2],
        )
        .unwrap();
        assert_eq!(registry.names(), ["gamma"]);

        let conflicting = [sampler_declaration("gamma", register_conflicting_gamma)];
        assert!(
            apply_sampler_declarations(
                &mut registry,
                TypeId::of::<SelectedSamplers>(),
                &conflicting,
            )
            .is_err()
        );
        assert_eq!(registry.names(), ["gamma"]);
    }
}
