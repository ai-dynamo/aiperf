// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Static dataset-format registration declarations and bundle application.

use std::any::TypeId;
use std::collections::BTreeMap;

use aiperf_core::registry::registry_id::RegistryId;
use aiperf_core::registry::registry_id::normalize_ident;
use linkme::distributed_slice;

use crate::dataset::DeclarationOrigin;
use crate::dataset::error::{DatasetError, Result};

use crate::dataset::loaders::LoaderRegistry;

/// One static dataset loader/composer declaration.
pub struct DatasetFormatRegistrationDeclaration {
    /// Private package-bundle marker selected by the application.
    pub bundle_type_id: fn() -> TypeId,
    /// Declaration source used for deterministic ordering and diagnostics.
    pub origin: DeclarationOrigin,
    /// Stable declared format name.
    pub id: &'static str,
    /// Observable built-in registration position.
    pub registration_order: u16,
    /// Construct and register the paired loader/composer.
    pub register: fn(&mut LoaderRegistry) -> Result<()>,
}

/// Static dataset format declarations linked into this executable.
#[distributed_slice]
pub static DATASET_FORMAT_REGISTRATIONS: [DatasetFormatRegistrationDeclaration];

/// Apply the format declarations owned by one explicit package bundle.
///
/// Only declarations whose bundle identity is `M` are constructed, in their
/// declared `registration_order`.
pub fn apply_dataset_format_bundle<M: 'static>(registry: &mut LoaderRegistry) -> Result<()> {
    apply_dataset_format_bundles(registry, &[TypeId::of::<M>()])
}

/// Apply the declarations of the selected package bundles in one pass.
///
/// Selecting several bundles together keeps the single global
/// `registration_order` sequence; a declaration whose bundle is not selected is
/// never constructed.
pub(crate) fn apply_dataset_format_bundles(
    registry: &mut LoaderRegistry,
    bundle_type_ids: &[TypeId],
) -> Result<()> {
    apply_dataset_format_declarations(registry, bundle_type_ids, &DATASET_FORMAT_REGISTRATIONS)
}

fn apply_dataset_format_declarations(
    registry: &mut LoaderRegistry,
    bundle_type_ids: &[TypeId],
    registrations: &[DatasetFormatRegistrationDeclaration],
) -> Result<()> {
    let mut declarations = registrations
        .iter()
        .filter(|declaration| bundle_type_ids.contains(&(declaration.bundle_type_id)()))
        .collect::<Vec<_>>();
    declarations.sort_by_key(|declaration| {
        (
            declaration.registration_order,
            declaration_id(declaration.id),
            declaration.origin,
        )
    });
    validate_format_declarations(&declarations)?;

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

fn validate_format_declarations(
    declarations: &[&DatasetFormatRegistrationDeclaration],
) -> Result<()> {
    let mut names = BTreeMap::new();
    let mut orders = BTreeMap::new();
    for declaration in declarations {
        let id = RegistryId::new(declaration.id).map_err(|_| {
            DatasetError::Validation(format!(
                "dataset format declaration at {} for {} has an empty ID",
                declaration.origin.module, declaration.origin.implementation
            ))
        })?;
        if let Some(existing) = names.insert(id.clone(), declaration.origin) {
            return Err(DatasetError::Validation(format!(
                "duplicate dataset format declaration {id:?}: {} ({}) and {} ({})",
                existing.module,
                existing.implementation,
                declaration.origin.module,
                declaration.origin.implementation,
            )));
        }
        if let Some(existing) = orders.insert(declaration.registration_order, declaration.origin) {
            return Err(DatasetError::Validation(format!(
                "duplicate dataset format declaration order {}: {} ({}) and {} ({})",
                declaration.registration_order,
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
    use std::sync::Arc;

    use crate::dataset::{DatasetError, DeclarationOrigin, Result};

    use super::{DatasetFormatRegistrationDeclaration, apply_dataset_format_declarations};
    use crate::dataset::loaders::compose::Composer;
    use crate::dataset::loaders::synthetic::{SyntheticComposer, SyntheticDatasetLoader};
    use crate::dataset::loaders::{DatasetFormatRegistration, LoaderRegistry};

    struct SelectedFormats;
    struct OtherSelectedFormats;
    struct UnselectedFormats;

    fn selected_formats() -> TypeId {
        TypeId::of::<SelectedFormats>()
    }

    fn other_selected_formats() -> TypeId {
        TypeId::of::<OtherSelectedFormats>()
    }

    fn unselected_formats() -> TypeId {
        TypeId::of::<UnselectedFormats>()
    }

    fn format(id: &str) -> DatasetFormatRegistration {
        DatasetFormatRegistration {
            name: id.into(),
            loader: Arc::new(SyntheticDatasetLoader),
            composer: Arc::new(SyntheticComposer) as Arc<dyn Composer>,
        }
    }

    fn register_alpha(registry: &mut LoaderRegistry) -> Result<()> {
        registry.register_declared("alpha", format("alpha"))
    }

    fn register_beta(registry: &mut LoaderRegistry) -> Result<()> {
        registry.register_declared("beta", format("beta"))
    }

    fn register_conflicting_alpha(registry: &mut LoaderRegistry) -> Result<()> {
        registry.register_declared("alpha", format("alpha"))
    }

    fn fail_format_registration(_registry: &mut LoaderRegistry) -> Result<()> {
        Err(DatasetError::Validation("format constructor failed".into()))
    }

    fn format_declaration(
        id: &'static str,
        registration_order: u16,
        register: fn(&mut LoaderRegistry) -> Result<()>,
    ) -> DatasetFormatRegistrationDeclaration {
        DatasetFormatRegistrationDeclaration {
            bundle_type_id: selected_formats,
            origin: DeclarationOrigin {
                module: "declaration::tests",
                implementation: id,
            },
            id,
            registration_order,
            register,
        }
    }

    #[test]
    fn format_declarations_validate_normalized_ids_and_orders_before_mutation() {
        let mut registry = LoaderRegistry::new();
        registry.register(format("manual")).unwrap();

        let duplicate_ids = [
            format_declaration("alpha-format", 1, register_alpha),
            format_declaration("alpha_format", 2, register_beta),
        ];
        let error =
            apply_dataset_format_declarations(&mut registry, &[selected_formats()], &duplicate_ids)
                .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("duplicate dataset format declaration")
        );
        assert_eq!(registry.names().collect::<Vec<_>>(), ["manual"]);

        let duplicate_orders = [
            format_declaration("alpha", 1, register_alpha),
            format_declaration("beta", 1, register_beta),
        ];
        let error = apply_dataset_format_declarations(
            &mut registry,
            &[selected_formats()],
            &duplicate_orders,
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("duplicate dataset format declaration order")
        );
        assert_eq!(registry.names().collect::<Vec<_>>(), ["manual"]);

        let mismatch = LoaderRegistry::new()
            .register_declared("declared", format("implementation"))
            .unwrap_err();
        assert!(mismatch.to_string().contains("does not match registration"));
        let mut registry = LoaderRegistry::new();
        let declarations = [
            format_declaration("beta", 2, register_beta),
            DatasetFormatRegistrationDeclaration {
                bundle_type_id: unselected_formats,
                origin: DeclarationOrigin {
                    module: "declaration::tests",
                    implementation: "unselected",
                },
                id: "unselected",
                registration_order: 0,
                register: register_alpha,
            },
            format_declaration("alpha", 1, register_alpha),
            format_declaration("failure", 3, fail_format_registration),
        ];

        let error =
            apply_dataset_format_declarations(&mut registry, &[selected_formats()], &declarations)
                .unwrap_err();
        assert!(error.to_string().contains("format constructor failed"));
        assert_eq!(registry.names().collect::<Vec<_>>(), Vec::<&str>::new());

        let declarations = &declarations[..3];
        apply_dataset_format_declarations(&mut registry, &[selected_formats()], declarations)
            .unwrap();
        assert_eq!(registry.names().collect::<Vec<_>>(), ["alpha", "beta"]);

        let conflicting = [format_declaration("alpha", 4, register_conflicting_alpha)];
        assert!(
            apply_dataset_format_declarations(&mut registry, &[selected_formats()], &conflicting)
                .is_err()
        );
        assert_eq!(registry.names().collect::<Vec<_>>(), ["alpha", "beta"]);
    }

    #[test]
    fn selected_bundles_register_in_global_order_and_exclude_unselected_formats() {
        let declarations = [
            format_declaration("beta", 2, register_beta),
            DatasetFormatRegistrationDeclaration {
                bundle_type_id: unselected_formats,
                origin: DeclarationOrigin {
                    module: "declaration::tests",
                    implementation: "unselected",
                },
                id: "unselected",
                registration_order: 0,
                register: register_alpha,
            },
            DatasetFormatRegistrationDeclaration {
                bundle_type_id: other_selected_formats,
                origin: DeclarationOrigin {
                    module: "declaration::tests",
                    implementation: "alpha",
                },
                id: "alpha",
                registration_order: 1,
                register: register_alpha,
            },
        ];
        let mut registry = LoaderRegistry::new();

        apply_dataset_format_declarations(&mut registry, &[selected_formats()], &declarations)
            .unwrap();
        assert_eq!(registry.names().collect::<Vec<_>>(), ["beta"]);

        let mut registry = LoaderRegistry::new();
        apply_dataset_format_declarations(
            &mut registry,
            &[selected_formats(), other_selected_formats()],
            &declarations,
        )
        .unwrap();
        assert_eq!(registry.names().collect::<Vec<_>>(), ["alpha", "beta"]);
    }
}
