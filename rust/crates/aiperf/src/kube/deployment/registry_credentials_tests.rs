// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real projected Secret layouts, explicit origin admission and no-follow escape refusals.

use std::{
    ffi::CString,
    os::unix::fs::{PermissionsExt, symlink},
};

use super::*;

fn access(ca: bool) -> RegistryAccess {
    let mut value = serde_json::json!({
        "registryOrigin":"https://registry.example",
        "credentials":{"secretName":"registry-auth","secretKey":".dockerconfigjson"},
        "tokenOrigins":["https://auth.example"]
    });
    if ca {
        value["ca"] = serde_json::json!({"secretName":"registry-ca","secretKey":"ca.pem"});
    }
    serde_json::from_value(value).unwrap()
}

fn projected(root: &Path, auth: &[u8], ca: Option<&[u8]>) {
    std::fs::create_dir(root.join("..revision")).unwrap();
    for (ordinal, bytes) in [(0, Some(auth)), (1, ca)] {
        if let Some(bytes) = bytes {
            let path = root.join(format!("..revision/{ordinal}"));
            std::fs::write(&path, bytes).unwrap();
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o440)).unwrap();
            symlink(format!("..data/{ordinal}"), root.join(ordinal.to_string())).unwrap();
        }
    }
    symlink("..revision", root.join("..data")).unwrap();
}

const AUTH: &[u8] = br#"{"auths":{"registry.example":{"auth":"dXNlcjpwYXNzd29yZA=="}}}"#;

#[test]
fn ordinary_secret_projections_snapshot_auth_and_explicit_ca_without_ambient_lookup() {
    let rcgen::CertifiedKey { cert, .. } =
        rcgen::generate_simple_self_signed(vec!["registry.example".into()]).unwrap();
    let pem = cert.pem();
    let root = tempfile::tempdir().unwrap();
    projected(root.path(), AUTH, Some(pem.as_bytes()));
    let loaded = ControllerRegistryAccess::load(
        Some(&access(true)),
        "https://registry.example",
        root.path(),
    )
    .unwrap();
    std::fs::remove_file(root.path().join("0")).unwrap();
    std::fs::remove_file(root.path().join("1")).unwrap();
    let (credentials, roots) = loaded.into_parts();
    assert_eq!(roots.as_deref(), Some(pem.as_bytes()));
    RegistryClient::new(
        "https://registry.example",
        credentials,
        Duration::from_secs(1),
        roots.as_deref(),
    )
    .unwrap();
    let (credentials, roots) =
        ControllerRegistryAccess::load(None, "https://registry.example", Path::new("/absent-root"))
            .unwrap()
            .into_parts();
    assert!(credentials.is_none() && roots.is_none());
    let mut ca_only = access(true);
    ca_only.credentials = None;
    ca_only.token_origins.clear();
    symlink("..data/1", root.path().join("1")).unwrap();
    let (credentials, roots) =
        ControllerRegistryAccess::load(Some(&ca_only), "https://registry.example", root.path())
            .unwrap()
            .into_parts();
    assert!(credentials.is_none());
    assert_eq!(roots.as_deref(), Some(pem.as_bytes()));
}

#[test]
fn credential_and_trust_projection_boundaries_fail_closed_and_redacted() {
    for (auth, ca) in [
        (
            AUTH.to_vec(),
            Some(b"not a public PEM private-canary".to_vec()),
        ),
        (vec![b' '; 128 * 1024 + 1], None),
        (b"private-credential-canary".to_vec(), None),
        (
            br#"{"auths":{"different.example":{"auth":"dXNlcjpwYXNzd29yZA=="}}}"#.to_vec(),
            None,
        ),
        (AUTH.to_vec(), Some(vec![b' '; MAX_CA_BYTES as usize + 1])),
    ] {
        let root = tempfile::tempdir().unwrap();
        projected(root.path(), &auth, ca.as_deref());
        let binding = access(ca.is_some());
        let error =
            ControllerRegistryAccess::load(Some(&binding), "https://registry.example", root.path())
                .err()
                .unwrap();
        assert!(!format!("{error:?} {error}").contains("private-"));
        assert!(std::error::Error::source(&error).is_none());
    }
    let root = tempfile::tempdir().unwrap();
    projected(root.path(), AUTH, None);
    assert!(
        ControllerRegistryAccess::load(
            Some(&access(false)),
            "https://unadmitted.example",
            Path::new("/absent")
        )
        .is_err()
    );
    std::fs::set_permissions(
        root.path().join("..revision/0"),
        std::fs::Permissions::from_mode(0o666),
    )
    .unwrap();
    assert!(
        ControllerRegistryAccess::load(
            Some(&access(false)),
            "https://registry.example",
            root.path()
        )
        .is_err()
    );
    assert!(
        ControllerRegistryAccess::load(
            Some(&access(true)),
            "https://registry.example",
            root.path()
        )
        .is_err()
    );
}

#[test]
fn projection_symlinks_cannot_escape_pinned_root_or_open_special_nodes() {
    let root = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let target = outside.path().join("private-path-canary");
    std::fs::write(&target, AUTH).unwrap();
    symlink(&target, root.path().join("0")).unwrap();
    assert!(
        ControllerRegistryAccess::load(
            Some(&access(false)),
            "https://registry.example",
            root.path()
        )
        .is_err()
    );
    std::fs::remove_file(root.path().join("0")).unwrap();
    symlink("../escape", root.path().join("0")).unwrap();
    assert!(
        ControllerRegistryAccess::load(
            Some(&access(false)),
            "https://registry.example",
            root.path()
        )
        .is_err()
    );
    std::fs::remove_file(root.path().join("0")).unwrap();
    let path = CString::new(root.path().join("0").as_os_str().as_encoded_bytes()).unwrap();
    // SAFETY: valid NUL-terminated owned fixture path, no external object is modified.
    assert_eq!(unsafe { libc::mkfifo(path.as_ptr(), 0o600) }, 0);
    assert!(
        ControllerRegistryAccess::load(
            Some(&access(false)),
            "https://registry.example",
            root.path()
        )
        .is_err()
    );
    let alias = outside.path().join("alias");
    symlink(root.path(), &alias).unwrap();
    assert!(
        ControllerRegistryAccess::load(Some(&access(false)), "https://registry.example", &alias)
            .is_err()
    );
}
