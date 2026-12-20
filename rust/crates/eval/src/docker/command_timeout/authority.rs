// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Host-only staging and per-command admission of the immutable static proof authority.

#[cfg(not(unix))]
use std::path::{Component, Path};
#[cfg(unix)]
use std::{
    fs,
    io::{Read, Write},
    path::{Component, Path, PathBuf},
};

#[cfg(unix)]
use super::{AUTHORITY_BYTES, AUTHORITY_SOURCE_DIRECTORY, AUTHORITY_TARGET, MAX_AUTHORITY_BYTES};
#[cfg(not(unix))]
use super::{AUTHORITY_BYTES, AUTHORITY_TARGET};

type ProofResult<T> = Result<T, ()>;

/// Evidence accepted for masking a writable host-source alias; none is a kernel probe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MaskEvidence {
    /// No writable source alias requires masking.
    NotRequired,
    /// Exact readonly HostConfig.Tmpfs declaration, without a redundant Mounts entry.
    DeclarationTrusted,
    /// Readonly mask also reported in the daemon's Mounts array, not kernel-observed.
    MountEntryReported,
}

fn normalized_absolute(path: &Path) -> bool {
    path.is_absolute()
        && path
            .components()
            .all(|part| matches!(part, Component::RootDir | Component::Normal(_)))
}

#[cfg(unix)]
pub(super) fn append_mounts(
    arguments: &mut Vec<String>,
    workspace: &Path,
    target: Option<&str>,
) -> ProofResult<()> {
    if AUTHORITY_BYTES.is_empty() {
        return Ok(());
    }
    let root = validate_workspace(workspace, target)?;
    let source = root.join(AUTHORITY_SOURCE_DIRECTORY);
    // A pre-existing directory, link, or task file is a reserved-name collision, not authority.
    fs::create_dir(&source).map_err(|_| ())?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        fs::set_permissions(&source, fs::Permissions::from_mode(0o755)).map_err(|_| ())?;
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o555)
            .custom_flags(libc::O_NOFOLLOW)
            .open(source.join("command-authority"))
            .map_err(|_| ())?;
        file.write_all(AUTHORITY_BYTES).map_err(|_| ())?;
    }
    #[cfg(not(unix))]
    {
        return Err(());
    }
    // Harbor parity:
    // task containers carry no capability drops and no no-new-privileges —
    // Harbor's compose files declare neither. SYS_ADMIN/SYS_PTRACE drops would
    // be inert anyway: both capabilities are outside Docker's default set, so
    // the meaningful property is the absent no-new-privileges, which keeps
    // authored sudo/su/setuid privilege gain available to the agent and the
    // shared-mode verifier. mount(2)/strace still fail for lack
    // of CAP_SYS_ADMIN/CAP_SYS_PTRACE, exactly as under Harbor. The
    // authority's readonly mount and the alias mask below are the retained
    // boundary; this is an accepted security tradeoff.
    arguments.extend([
        "--mount".to_owned(),
        format!(
            "type=bind,source={},target={AUTHORITY_TARGET},readonly",
            source.display()
        ),
    ]);
    // The independent helper mount is readonly, but the workspace ancestor is writable.
    // Mask its alias AFTER that workspace bind; otherwise root can mutate the host source.
    if let Some(target) = target {
        arguments.extend([
            "--tmpfs".to_owned(),
            format!("{target}/{AUTHORITY_SOURCE_DIRECTORY}:ro,nosuid,nodev,noexec,size=4096"),
        ]);
    }
    Ok(())
}

/// Read-only admission half of [`append_mounts`]: canonicalizes the workspace
/// and applies every reserved-path rule without creating the source directory
/// or writing bytes, so task-mechanism admission stays free of host effects.
/// Returns the canonical workspace root for the reserved-source existence
/// check.
#[cfg(unix)]
pub(super) fn validate_workspace(workspace: &Path, target: Option<&str>) -> ProofResult<PathBuf> {
    let root = fs::canonicalize(workspace).map_err(|_| ())?;
    if !normalized_absolute(&root) || root.to_string_lossy().contains([',', ':']) {
        return Err(());
    }
    if let Some(target) = target {
        let path = Path::new(target);
        if !normalized_absolute(path)
            || target.contains([',', ':'])
            || Path::new(AUTHORITY_TARGET).starts_with(path)
            || path.starts_with(AUTHORITY_TARGET)
            || path
                .components()
                .any(|part| part.as_os_str() == AUTHORITY_SOURCE_DIRECTORY)
        {
            return Err(());
        }
    }
    Ok(root)
}

#[cfg(not(unix))]
pub(super) fn append_mounts(
    _arguments: &mut Vec<String>,
    _workspace: &Path,
    _target: Option<&str>,
) -> ProofResult<()> {
    if AUTHORITY_BYTES.is_empty() {
        Ok(())
    } else {
        Err(())
    }
}

#[cfg(unix)]
fn read_authority(source: &Path) -> ProofResult<()> {
    if AUTHORITY_BYTES.is_empty()
        || AUTHORITY_BYTES.len() > MAX_AUTHORITY_BYTES
        || !normalized_absolute(source)
        || source
            .file_name()
            .is_none_or(|name| name != AUTHORITY_SOURCE_DIRECTORY)
    {
        return Err(());
    }
    let metadata = fs::symlink_metadata(source).map_err(|_| ())?;
    if !metadata.is_dir() || metadata.file_type().is_symlink() {
        return Err(());
    }
    #[cfg(unix)]
    let file = {
        use std::os::unix::fs::OpenOptionsExt;
        fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(source.join("command-authority"))
            .map_err(|_| ())?
    };
    #[cfg(not(unix))]
    {
        return Err(());
    }
    #[cfg(unix)]
    {
        let metadata = file.metadata().map_err(|_| ())?;
        if !metadata.is_file() || metadata.len() != AUTHORITY_BYTES.len() as u64 {
            return Err(());
        }
        let mut bytes = Vec::new();
        file.take(MAX_AUTHORITY_BYTES as u64 + 1)
            .read_to_end(&mut bytes)
            .map_err(|_| ())?;
        if bytes != AUTHORITY_BYTES {
            return Err(());
        }
    }
    Ok(())
}

#[cfg(not(unix))]
fn read_authority(_source: &Path) -> ProofResult<()> {
    Err(())
}

fn string(value: &serde_json::Value, key: &str) -> ProofResult<String> {
    value
        .get(key)
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned)
        .ok_or(())
}

pub(super) fn validate_inspect(bytes: &[u8], container: &str) -> ProofResult<MaskEvidence> {
    if bytes.len() >= crate::docker::MAX_DOCKER_COMMAND_OUTPUT_BYTES {
        return Err(());
    }
    let value: serde_json::Value = serde_json::from_slice(bytes).map_err(|_| ())?;
    if string(&value, "Name")? != format!("/{container}") && string(&value, "Id")? != container {
        return Err(());
    }
    if value
        .get("State")
        .and_then(|state| state.get("Running"))
        .and_then(serde_json::Value::as_bool)
        != Some(true)
    {
        return Err(());
    }
    let host = value.get("HostConfig").ok_or(())?;
    if host.get("Privileged").and_then(serde_json::Value::as_bool) != Some(false)
        || !string(host, "PidMode")?.is_empty()
    {
        return Err(());
    }
    // Capability drops and no-new-privileges are deliberately NOT required:
    // the create path applies none (Harbor parity; see append_mounts), so the
    // daemon record shows none. Any capability ADDS cannot be one this path
    // created and are refused, regardless of Docker's spelling normalization.
    let adds = host.get("CapAdd").ok_or(())?;
    if !(adds.is_null() || adds.as_array().is_some_and(Vec::is_empty)) {
        return Err(());
    }
    let mounts = value
        .get("Mounts")
        .and_then(serde_json::Value::as_array)
        .ok_or(())?;
    let authority = mounts
        .iter()
        .filter(|mount| {
            mount.get("Destination").and_then(serde_json::Value::as_str) == Some(AUTHORITY_TARGET)
        })
        .collect::<Vec<_>>();
    let [authority] = authority.as_slice() else {
        return Err(());
    };
    if string(authority, "Type")? != "bind"
        || authority.get("RW").and_then(serde_json::Value::as_bool) != Some(false)
    {
        return Err(());
    }
    let source = string(authority, "Source")?;
    let source = Path::new(&source);
    // Re-read the host file the daemon mounted (Docker Desktop for Mac may
    // report it by its VM path); the alias checks below compare the daemon's
    // reported sources with one another, in its own namespace.
    read_authority(&crate::docker::runtime::daemon_bind_source_host_path(
        source,
    ))?;
    let empty_tmpfs = serde_json::Map::new();
    // Docker omits `HostConfig.Tmpfs` (`omitempty`) when the container
    // declares no tmpfs, so an absent key is the empty declaration set. A
    // writable alias of the authority source still requires its exact
    // readonly mask declaration below, which an empty set never satisfies.
    let tmpfs = match host.get("Tmpfs") {
        None | Some(serde_json::Value::Null) => &empty_tmpfs,
        Some(serde_json::Value::Object(values)) => values,
        _ => return Err(()),
    };
    for (target, options) in tmpfs {
        let target = Path::new(target);
        if !normalized_absolute(target)
            || Path::new(AUTHORITY_TARGET).starts_with(target)
            || target.starts_with(AUTHORITY_TARGET)
            || target.starts_with("/proc")
            || Path::new("/proc").starts_with(target)
        {
            return Err(());
        }
        if !options.is_string() {
            return Err(());
        }
    }
    let mut evidence = MaskEvidence::NotRequired;
    for mount in mounts {
        if std::ptr::eq(mount, *authority) {
            continue;
        }
        let target = string(mount, "Destination")?;
        let target = Path::new(&target);
        if !normalized_absolute(target)
            || target.starts_with(AUTHORITY_TARGET)
            || Path::new(AUTHORITY_TARGET).starts_with(target)
            || target.starts_with("/proc")
            || Path::new("/proc").starts_with(target)
        {
            return Err(());
        }
        if string(mount, "Type")? != "bind" {
            continue;
        }
        let alias = string(mount, "Source")?;
        let alias = Path::new(&alias);
        let writable = mount
            .get("RW")
            .and_then(serde_json::Value::as_bool)
            .ok_or(())?;
        if alias.starts_with(source) && writable {
            return Err(());
        }
        if let Ok(relative) = source.strip_prefix(alias)
            && writable
        {
            let masked = target.join(relative);
            let Some(options) = tmpfs
                .get(masked.to_str().ok_or(())?)
                .and_then(serde_json::Value::as_str)
            else {
                return Err(());
            };
            let flags = options.split(',').collect::<Vec<_>>();
            if !flags.contains(&"ro") || flags.contains(&"rw") {
                return Err(());
            }
            let mut mask_count = 0;
            for other in mounts {
                let destination = string(other, "Destination")?;
                let destination = Path::new(&destination);
                if destination == masked {
                    if string(other, "Type")? != "tmpfs"
                        || other.get("RW").and_then(serde_json::Value::as_bool) != Some(false)
                    {
                        return Err(());
                    }
                    mask_count += 1;
                } else if destination.starts_with(&masked) {
                    return Err(());
                }
            }
            // Docker's --tmpfs declaration can exist only in HostConfig.Tmpfs, not Mounts.
            // Its exact readonly declaration above is daemon authority; any reported mount
            // must agree, and duplicate/descendant mounts still refuse admission.
            if mask_count > 1 {
                return Err(());
            }
            evidence = if mask_count == 0 || evidence == MaskEvidence::DeclarationTrusted {
                MaskEvidence::DeclarationTrusted
            } else {
                MaskEvidence::MountEntryReported
            };
        }
    }
    Ok(evidence)
}

#[cfg(all(test, unix))]
#[expect(
    clippy::unwrap_used,
    reason = "panic-lint ratchet: test code under cfg(all(test, ...)), which clippy does not treat as test code"
)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn fixture(root: &Path) -> Value {
        let root = fs::canonicalize(root).unwrap();
        let source = root.join(AUTHORITY_SOURCE_DIRECTORY);
        json!({
            "Name": "/exact-container", "Id": "daemon-id", "State": {"Running": true},
            "HostConfig": {
                "Privileged": false, "PidMode": "", "CapAdd": null,
                "CapDrop": null,
                "SecurityOpt": null,
                "Tmpfs": {format!("/work/{AUTHORITY_SOURCE_DIRECTORY}"): "ro,nosuid,nodev,noexec,size=4096"}
            },
            "Mounts": [
                {"Type": "bind", "Source": source, "Destination": AUTHORITY_TARGET, "RW": false},
                {"Type": "bind", "Source": root, "Destination": "/work", "RW": true}
            ]
        })
    }

    fn admitted(value: &Value) -> bool {
        validate_inspect(&serde_json::to_vec(value).unwrap(), "exact-container").is_ok()
    }

    #[test]
    fn admission_requires_exact_immutable_authority_and_mask() {
        let root = tempfile::TempDir::new().unwrap();
        let mut arguments = Vec::new();
        super::super::append_workspace_bind(&mut arguments, root.path(), "/work").unwrap();
        append_mounts(&mut arguments, root.path(), Some("/work")).unwrap();
        let value = fixture(root.path());
        if AUTHORITY_BYTES.is_empty() {
            assert!(!admitted(&value));
            return;
        }
        assert_eq!(
            validate_inspect(&serde_json::to_vec(&value).unwrap(), "exact-container"),
            Ok(MaskEvidence::DeclarationTrusted)
        );
        let mask = json!({
            "Type": "tmpfs", "Destination": format!("/work/{AUTHORITY_SOURCE_DIRECTORY}"),
            "RW": false
        });
        let mut reported = value.clone();
        reported["Mounts"]
            .as_array_mut()
            .unwrap()
            .push(mask.clone());
        assert_eq!(
            validate_inspect(&serde_json::to_vec(&reported).unwrap(), "exact-container"),
            Ok(MaskEvidence::MountEntryReported)
        );
        for (pointer, replacement) in [
            ("/Mounts/2/RW", json!(true)),
            ("/Mounts/2/Type", json!("bind")),
        ] {
            let mut conflicting = reported.clone();
            *conflicting.pointer_mut(pointer).unwrap() = replacement;
            assert!(!admitted(&conflicting), "{pointer}");
        }
        reported["Mounts"].as_array_mut().unwrap().push(mask);
        assert!(!admitted(&reported), "duplicate reported mask");
        let mut writable = value.clone();
        writable["HostConfig"]["Tmpfs"][format!("/work/{AUTHORITY_SOURCE_DIRECTORY}")] =
            json!("ro,rw");
        assert!(!admitted(&writable), "conflicting declaration flags");
        assert!(
            arguments.iter().position(|arg| arg == "--tmpfs").unwrap()
                > arguments.iter().position(|arg| arg == "--mount").unwrap()
        );
        assert!(append_mounts(&mut Vec::new(), root.path(), Some("/work")).is_err());
        for (pointer, replacement) in [
            ("/Name", json!("/wrong")),
            ("/State/Running", json!(false)),
            ("/HostConfig/Privileged", json!(true)),
            ("/HostConfig/PidMode", json!("host")),
            ("/HostConfig/CapAdd", json!(["ALL"])),
            ("/HostConfig/CapAdd", json!(["CAP_SYS_PTRACE"])),
            ("/HostConfig/CapAdd", json!(["SYS_ADMIN"])),
            ("/HostConfig/CapAdd", json!(["sys_admin"])),
            ("/HostConfig/CapAdd", json!(["cap_sys_ptrace"])),
            ("/HostConfig/CapAdd", json!(["CAP_ſYS_ADMIN"])),
            ("/HostConfig/CapAdd", json!(["NET_BIND_SERVICE"])),
            ("/HostConfig/CapAdd", json!([1])),
            ("/HostConfig/Tmpfs", Value::Null),
            ("/Mounts/0/RW", json!(true)),
            ("/Mounts/0/Type", json!("volume")),
        ] {
            let mut altered = value.clone();
            *altered.pointer_mut(pointer).unwrap() = replacement;
            assert!(!admitted(&altered), "{pointer}");
        }
        for target in ["/proc", "/proc/1/stat", AUTHORITY_TARGET, "/"] {
            let mut altered = value.clone();
            altered["HostConfig"]["Tmpfs"][target] = json!("ro");
            assert!(!admitted(&altered), "{target}");
        }
        for target in [
            "/proc/1/stat",
            "/aiperf-command-authority/child",
            "/work/.aiperf-command-authority-source/child",
        ] {
            let mut altered = value.clone();
            altered["Mounts"]
                .as_array_mut()
                .unwrap()
                .push(json!({"Type": "tmpfs", "Destination": target, "RW": false}));
            assert!(!admitted(&altered), "{target}");
        }
        let mut no_alias = value.clone();
        no_alias["Mounts"].as_array_mut().unwrap().truncate(1);
        no_alias["HostConfig"]["Tmpfs"] = Value::Null;
        assert!(admitted(&no_alias));
        // Docker omits an empty `HostConfig.Tmpfs`: a workspace-less
        // container (no alias, no mask) reports no key at all.
        no_alias["HostConfig"]
            .as_object_mut()
            .unwrap()
            .remove("Tmpfs");
        assert!(admitted(&no_alias));
        // The absent key never stands in for a required mask: a writable
        // workspace alias without its declaration is refused.
        let mut unmasked = value.clone();
        unmasked["HostConfig"]
            .as_object_mut()
            .unwrap()
            .remove("Tmpfs");
        assert!(!admitted(&unmasked));
        unmasked["HostConfig"]["Tmpfs"] = json!("ro");
        assert!(!admitted(&unmasked), "a non-object Tmpfs is refused");
    }

    /// Harbor parity: the task-container create argv carries no capability
    /// drops and no no-new-privileges — only the authority's readonly mount
    /// and the alias mask. Pinning this keeps a regression from silently
    /// reintroducing no-new-privileges, which breaks authored sudo/su/setuid
    /// privilege gain; SYS_ADMIN/SYS_PTRACE drops would be inert anyway, as
    /// both are outside Docker's default capability set.
    #[test]
    fn task_create_argv_carries_no_capability_drops() {
        let root = tempfile::TempDir::new().unwrap();
        let mut arguments = Vec::new();
        super::super::append_workspace_bind(&mut arguments, root.path(), "/work").unwrap();
        append_mounts(&mut arguments, root.path(), Some("/work")).unwrap();
        assert!(
            !arguments.iter().any(|argument| argument == "--cap-drop"),
            "{arguments:?}"
        );
        assert!(
            !arguments
                .iter()
                .any(|argument| argument == "--security-opt"),
            "{arguments:?}"
        );
        assert!(
            !arguments
                .iter()
                .any(|argument| argument.contains("no-new-privileges")),
            "{arguments:?}"
        );
    }

    #[test]
    fn staging_refuses_reserved_paths_and_source_replacement() {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let root = tempfile::TempDir::new().unwrap();
        if AUTHORITY_BYTES.is_empty() {
            assert!(read_authority(root.path()).is_err());
            return;
        }
        for target in [
            "/",
            "/aiperf-command-authority/child",
            "relative",
            "/work/../work",
            "/work/.aiperf-command-authority-source",
        ] {
            assert!(append_mounts(&mut Vec::new(), root.path(), Some(target)).is_err());
        }
        append_mounts(&mut Vec::new(), root.path(), None).unwrap();
        let source = root.path().join(AUTHORITY_SOURCE_DIRECTORY);
        assert!(read_authority(&source).is_ok());
        let helper = source.join("command-authority");
        fs::set_permissions(&helper, fs::Permissions::from_mode(0o755)).unwrap();
        fs::write(&helper, b"different bytes").unwrap();
        assert!(read_authority(&source).is_err());
        fs::remove_file(&helper).unwrap();
        symlink("/dev/zero", &helper).unwrap();
        assert!(read_authority(&source).is_err());
        fs::remove_file(&helper).unwrap();
        let name = std::ffi::CString::new(helper.as_os_str().as_encoded_bytes()).unwrap();
        // SAFETY: name is NUL-terminated; creates only this test's reserved FIFO.
        assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
        assert!(read_authority(&source).is_err());
    }
}
