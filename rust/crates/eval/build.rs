// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Embed a statically linked command-proof authority without task-image dependencies.
//!
//! The helper executes inside task containers under the Docker daemon's Linux
//! kernel, so it is always a static Linux ELF: built with the host toolchain's
//! static C runtime on a Linux host, and on macOS for the same-architecture
//! `<arch>-unknown-linux-musl` target, because Docker Desktop, OrbStack and
//! colima run their Linux VM on the Mac's own CPU architecture. The musl build
//! links with rustc's bundled `rust-lld` and self-contained runtime, so it
//! needs only `rustup target add <arch>-unknown-linux-musl`, no C toolchain.
//! Native Linux and macOS builds fail if the helper cannot be embedded;
//! a successfully packaged CLI must not defer a missing build dependency to eval.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "build script: a panic fails the build with a diagnostic"
)]

use std::{
    env,
    ffi::OsStr,
    path::{Path, PathBuf},
    process::Command,
};

/// Build-script cfg set when this build compiles the helper for its own native
/// Linux target, so a test can require that the helper was actually embedded.
const NATIVE_HELPER_CFG: &str = "aiperf_command_authority_native";
/// Direct-rustc cfg that selects the standalone helper's crate-root protocol.
const STANDALONE_HELPER_CFG: &str = "aiperf_command_authority_standalone";

fn main() {
    // Every helper path is anchored at the manifest directory, never the
    // build script's working directory, so a moved package or source fails
    // here instead of silently embedding an unavailable helper.
    let manifest_dir =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("Cargo CARGO_MANIFEST_DIR"));
    let helper_root = manifest_dir.join("command-authority");
    let helper_main = helper_root.join("main.rs");
    println!("cargo:rerun-if-changed={}", helper_root.display());
    for attached in path_attached_sources(&helper_main) {
        println!("cargo:rerun-if-changed={}", attached.display());
        // A path-attached module's children live in the sibling directory.
        let children = attached.with_extension("");
        if children.is_dir() {
            println!("cargo:rerun-if-changed={}", children.display());
        }
    }
    println!("cargo:rerun-if-env-changed=RUSTC");
    println!("cargo:rustc-check-cfg=cfg({NATIVE_HELPER_CFG})");
    println!("cargo:rustc-check-cfg=cfg({STANDALONE_HELPER_CFG})");
    let rustc = env::var_os("RUSTC").expect("Cargo rustc");
    // command_authority_source_unit_tests uses this compiler when RUSTC is unset.
    println!(
        "cargo:rustc-env=AIPERF_EVAL_BUILD_RUSTC={}",
        rustc.to_string_lossy()
    );
    let output =
        PathBuf::from(env::var_os("OUT_DIR").expect("Cargo OUT_DIR")).join("command-authority");
    let target = env::var("TARGET").expect("Cargo target");
    let host = env::var("HOST").expect("Cargo host");
    let arch = env::var("CARGO_CFG_TARGET_ARCH").expect("Cargo architecture");
    let is_supported_arch = matches!(arch.as_str(), "x86_64" | "aarch64");
    let mut command = Command::new(&rustc);
    command.arg(&helper_main).args([
        "--edition=2024",
        "--crate-name=aiperf_command_authority",
        "--cfg",
        STANDALONE_HELPER_CFG,
        "--target",
    ]);
    // Never retain an earlier helper when a source/toolchain check or link fails.
    std::fs::write(&output, []).expect("clear command-authority output");
    let unavailable = match env::var("CARGO_CFG_TARGET_OS").as_deref() {
        Ok("linux") if is_supported_arch && host == target => {
            // A native Linux build must embed the helper; the crate's tests
            // assert it under this cfg.
            println!("cargo:rustc-cfg={NATIVE_HELPER_CFG}");
            require_helper_source_compiles(&rustc, &helper_main, &target, &output);
            command.args([
                target.as_str(),
                "-C",
                "target-feature=+crt-static",
                "-C",
                "relocation-model=static",
                "-C",
                "opt-level=s",
                "-C",
                "panic=abort",
                "-C",
                "link-arg=-static",
            ]);
            "compilation failed; install the static C runtime (glibc-static on RHEL/manylinux; enable PowerTools on EL8 or CRB/CodeReady Builder on EL9 if needed; libc6-dev on Debian/Ubuntu) and rebuild".to_owned()
        }
        Ok("macos") if is_supported_arch => {
            let helper_target = format!("{arch}-unknown-linux-musl");
            let remedy = format!(
                "compilation for {helper_target} failed; install its standard library with `rustup target add {helper_target}` (the next build retries)"
            );
            let sysroot = rustc_sysroot(&rustc);
            if let Some(sysroot) = &sysroot {
                // Cargo watches these, so `rustup target add` (or a toolchain
                // update) reruns this script instead of keeping an empty helper;
                // a missing path reruns it on every build until it appears.
                let rustlib = sysroot.join("lib/rustlib");
                println!(
                    "cargo:rerun-if-changed={}",
                    rustlib.join(&helper_target).join("lib").display()
                );
                println!(
                    "cargo:rerun-if-changed={}",
                    rustlib.join(&host).join("bin/rust-lld").display()
                );
            }
            let Some(linker) = sysroot.and_then(|sysroot| bundled_rust_lld(&sysroot, &host)) else {
                panic!(
                    "static command-authority helper unavailable: rustc's bundled rust-lld was not found for host {host}; repair the Rust toolchain and rebuild"
                );
            };
            let mut linker_flag = std::ffi::OsString::from("linker=");
            linker_flag.push(&linker);
            command
                .arg(&helper_target)
                .arg("-C")
                .arg(linker_flag)
                .args([
                    "-C",
                    "linker-flavor=ld.lld",
                    "-C",
                    "link-self-contained=yes",
                    "-C",
                    "target-feature=+crt-static",
                    "-C",
                    "relocation-model=static",
                    "-C",
                    "opt-level=s",
                    "-C",
                    "panic=abort",
                ]);
            remedy
        }
        _ => {
            // Keep the already cleared marker; never use task-image executables.
            return;
        }
    };
    let result = command.arg("-o").arg(&output).status();
    if !matches!(&result, Ok(status) if status.success()) {
        std::fs::write(&output, []).expect("clear unavailable helper");
        panic!(
            "static command-authority helper unavailable: {unavailable}; compiler result: {result:?}"
        );
    }
    let bytes = std::fs::read(&output).expect("read generated authority ELF");
    assert!(
        is_static_elf(&bytes, &arch),
        "command authority must be static ELF without PT_INTERP"
    );
}

/// The sources `main.rs` attaches with `#[path = "..."]`, resolved against
/// the helper directory. Panics when an attachment names a missing file, before
/// invoking the compiler, so moved module errors identify the broken attachment.
fn path_attached_sources(helper_main: &Path) -> Vec<PathBuf> {
    let source = std::fs::read_to_string(helper_main).unwrap_or_else(|error| {
        panic!(
            "read command-authority helper source {}: {error}",
            helper_main.display()
        )
    });
    let helper_root = helper_main.parent().expect("helper main.rs has a parent");
    source
        .lines()
        .filter_map(|line| {
            line.trim()
                .strip_prefix("#[path = \"")?
                .strip_suffix("\"]")
        })
        .map(|attachment| {
            let resolved = helper_root.join(attachment);
            assert!(
                resolved.is_file(),
                "command-authority helper attaches `{attachment}`, but {} does not exist; update its #[path] after moving the source",
                resolved.display()
            );
            resolved
        })
        .collect()
}

/// Type-check the helper without linking and fail the build when its source
/// does not compile. A source defect is never an environment gap.
/// A compiler that cannot be spawned falls through to the full compile, which
/// fails the build with the missing-toolchain diagnostic.
fn require_helper_source_compiles(rustc: &OsStr, helper_main: &Path, target: &str, output: &Path) {
    let status = Command::new(rustc)
        .arg(helper_main)
        .args([
            "--edition=2024",
            "--crate-name=aiperf_command_authority",
            "--crate-type=bin",
            "--emit=metadata",
            "--cfg",
            STANDALONE_HELPER_CFG,
            "--target",
            target,
            "-o",
        ])
        .arg(output.with_extension("rmeta"))
        .status();
    if let Ok(status) = status {
        assert!(
            status.success(),
            "command-authority helper source does not compile ({status}): {}; the helper is required on native Linux builds",
            helper_main.display()
        );
    }
}

fn rustc_sysroot(rustc: &OsStr) -> Option<PathBuf> {
    let output = Command::new(rustc)
        .args(["--print", "sysroot"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let sysroot = String::from_utf8(output.stdout).ok()?;
    Some(PathBuf::from(sysroot.trim()))
}

/// rustc's bundled linker, `<sysroot>/lib/rustlib/<host>/bin/rust-lld`.
fn bundled_rust_lld(sysroot: &Path, host: &str) -> Option<PathBuf> {
    let linker = sysroot.join("lib/rustlib").join(host).join("bin/rust-lld");
    linker.is_file().then_some(linker)
}

fn is_static_elf(bytes: &[u8], arch: &str) -> bool {
    // Both supported native architectures are little-endian ELF64. Refuse malformed tables.
    if bytes.len() < 64 || bytes.len() > 16 * 1024 * 1024 || &bytes[..7] != b"\x7fELF\x02\x01\x01" {
        return false;
    }
    let u16_at = |offset| u16::from_le_bytes([bytes[offset], bytes[offset + 1]]);
    let machine = match arch {
        "x86_64" => 62,
        "aarch64" => 183,
        _ => return false,
    };
    if u16_at(18) != machine {
        return false;
    }
    let mut offset_bytes = [0; 8];
    offset_bytes.copy_from_slice(&bytes[32..40]);
    let Ok(offset) = usize::try_from(u64::from_le_bytes(offset_bytes)) else {
        return false;
    };
    let size = usize::from(u16_at(54));
    let count = usize::from(u16_at(56));
    if size < 56
        || count == 0
        || size
            .checked_mul(count)
            .and_then(|length| offset.checked_add(length))
            .is_none_or(|end| end > bytes.len())
    {
        return false;
    }
    (0..count).all(|index| {
        let start = offset + index * size;
        u32::from_le_bytes(
            bytes[start..start + 4]
                .try_into()
                .expect("validated program header"),
        ) != 3
    })
}

#[cfg(test)]
mod tests {
    use super::is_static_elf;

    // Run the actual build-script entry in a separate process so Cargo's environment
    // and parallel tests cannot be modified by this regression.
    #[test]
    #[ignore = "subprocess fixture for unavailable-toolchain tests"]
    fn run_build_script() {
        super::main();
    }

    #[cfg(unix)]
    #[test]
    fn missing_static_toolchain_fails_and_clears_stale_helper() {
        use std::{fs, os::unix::fs::PermissionsExt, process::Command};

        let root = tempfile::tempdir().unwrap();
        let compiler = root.path().join("no-static-runtime");
        fs::write(
            &compiler,
            "#!/bin/sh\ncase \"$*\" in *--emit=metadata*) exit 0;; esac\nprintf 'partial ELF' > \"$OUT_DIR/command-authority\"\nprintf 'simulated linker failure: cannot find libc.a\\n' >&2\nexit 1\n",
        )
        .unwrap();
        fs::set_permissions(&compiler, fs::Permissions::from_mode(0o700)).unwrap();
        let marker = root.path().join("command-authority");
        for rustc in [&compiler, &root.path().join("missing-rustc")] {
            fs::write(&marker, b"stale executable must not survive").unwrap();
            let output = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    &format!(
                        "{}::run_build_script",
                        module_path!().split_once("::").unwrap().1
                    ),
                    "--ignored",
                    "--nocapture",
                ])
                .env("OUT_DIR", root.path())
                .env("RUSTC", rustc)
                .env("TARGET", "x86_64-unknown-linux-gnu")
                .env("HOST", "x86_64-unknown-linux-gnu")
                .env("CARGO_CFG_TARGET_ARCH", "x86_64")
                .env("CARGO_CFG_TARGET_OS", "linux")
                .output()
                .unwrap();
            assert!(!output.status.success(), "{output:?}");
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                stderr.contains("static command-authority helper unavailable"),
                "{stderr}"
            );
            assert!(stderr.contains("glibc-static"), "{stderr}");
            assert!(fs::read(&marker).unwrap().is_empty());
        }
    }

    /// Runs the build-script entry for a native Linux target in a child process.
    #[cfg(unix)]
    fn run_for_native_linux(
        out_dir: &std::path::Path,
        rustc: &std::path::Path,
        manifest_dir: Option<&std::path::Path>,
    ) -> std::process::Output {
        let mut command = std::process::Command::new(std::env::current_exe().unwrap());
        command
            .args([
                "--exact",
                &format!(
                    "{}::run_build_script",
                    module_path!().split_once("::").unwrap().1
                ),
                "--ignored",
                "--nocapture",
            ])
            .env("OUT_DIR", out_dir)
            .env("RUSTC", rustc)
            .env(
                "TARGET",
                format!("{}-unknown-linux-gnu", std::env::consts::ARCH),
            )
            .env(
                "HOST",
                format!("{}-unknown-linux-gnu", std::env::consts::ARCH),
            )
            .env("CARGO_CFG_TARGET_ARCH", std::env::consts::ARCH)
            .env("CARGO_CFG_TARGET_OS", "linux");
        if let Some(manifest_dir) = manifest_dir {
            command.env("CARGO_MANIFEST_DIR", manifest_dir);
        }
        command.output().unwrap()
    }

    /// Exercise the actual compiler/linker path, not a synthetic successful rustc.
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    #[test]
    fn native_linux_build_embeds_a_static_helper() {
        let root = tempfile::tempdir().unwrap();
        let rustc =
            std::path::PathBuf::from(option_env!("AIPERF_EVAL_BUILD_RUSTC").unwrap_or("rustc"));
        let output = run_for_native_linux(root.path(), &rustc, None);
        assert!(output.status.success(), "{output:?}");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(stdout.contains("test result: ok. 1 passed;"), "{stdout}");
        let helper = std::fs::read(root.path().join("command-authority")).unwrap();
        assert!(is_static_elf(&helper, std::env::consts::ARCH));
    }

    /// A helper source that does not compile is a defect, not a missing static
    /// runtime: the native Linux build fails instead of embedding nothing.
    #[cfg(unix)]
    #[test]
    fn native_linux_helper_source_defect_fails_the_build() {
        use std::{fs, os::unix::fs::PermissionsExt};

        let root = tempfile::tempdir().unwrap();
        let compiler = root.path().join("rustc-rejecting-source");
        fs::write(
            &compiler,
            "#!/bin/sh\nprintf 'error[E0583]: file not found for module\\n' >&2\nexit 1\n",
        )
        .unwrap();
        fs::set_permissions(&compiler, fs::Permissions::from_mode(0o700)).unwrap();
        let output = run_for_native_linux(root.path(), &compiler, None);
        assert!(!output.status.success(), "{output:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("command-authority helper source does not compile"),
            "{stderr}"
        );
    }

    /// A `#[path]` attachment that no longer resolves fails before any compile.
    #[cfg(unix)]
    #[test]
    fn missing_path_attachment_fails_the_build() {
        use std::fs;

        let root = tempfile::tempdir().unwrap();
        let helper = root.path().join("command-authority");
        fs::create_dir_all(&helper).unwrap();
        fs::write(
            helper.join("main.rs"),
            "#[path = \"../moved/task_protocol.rs\"]\nmod task_protocol;\nfn main() {}\n",
        )
        .unwrap();
        let output = run_for_native_linux(
            root.path(),
            &root.path().join("unused-rustc"),
            Some(root.path()),
        );
        assert!(!output.status.success(), "{output:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("attaches `../moved/task_protocol.rs`"),
            "{stderr}"
        );
    }

    /// Runs the build-script entry for a macOS target in a child process.
    #[cfg(unix)]
    fn run_for_macos(
        out_dir: &std::path::Path,
        rustc: &std::path::Path,
        host: &str,
        arch: &str,
    ) -> std::process::Output {
        std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                &format!(
                    "{}::run_build_script",
                    module_path!().split_once("::").unwrap().1
                ),
                "--ignored",
                "--nocapture",
            ])
            .env("OUT_DIR", out_dir)
            .env("RUSTC", rustc)
            .env("TARGET", format!("{arch}-apple-darwin"))
            .env("HOST", host)
            .env("CARGO_CFG_TARGET_ARCH", arch)
            .env("CARGO_CFG_TARGET_OS", "macos")
            .output()
            .unwrap()
    }

    #[cfg(unix)]
    #[test]
    fn macos_cross_build_without_musl_std_fails_with_rustup_remedy() {
        use std::{fs, os::unix::fs::PermissionsExt};

        let root = tempfile::tempdir().unwrap();
        let host = "test-host-triple";
        let linker = root
            .path()
            .join("sysroot/lib/rustlib")
            .join(host)
            .join("bin");
        fs::create_dir_all(&linker).unwrap();
        fs::write(linker.join("rust-lld"), b"").unwrap();
        // The fake rustc reports the fixture sysroot, then fails the helper
        // compile the way a missing `<arch>-unknown-linux-musl` std does.
        let compiler = root.path().join("rustc-without-musl-std");
        fs::write(
            &compiler,
            format!(
                "#!/bin/sh\nif [ \"$1\" = --print ]; then printf '%s\\n' '{}'; exit 0; fi\nprintf \"error[E0463]: can't find crate for std\\n\" >&2\nexit 1\n",
                root.path().join("sysroot").display()
            ),
        )
        .unwrap();
        fs::set_permissions(&compiler, fs::Permissions::from_mode(0o700)).unwrap();
        let marker = root.path().join("command-authority");
        for arch in ["aarch64", "x86_64"] {
            fs::write(&marker, b"stale executable must not survive").unwrap();
            let output = run_for_macos(root.path(), &compiler, host, arch);
            assert!(!output.status.success(), "{output:?}");
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                stderr.contains(&format!(
                    "rustup target add {arch}-unknown-linux-musl` (the next build retries)"
                )),
                "{stderr}"
            );
            let stdout = String::from_utf8(output.stdout).unwrap();
            // Installing the target changes the watched path, so Cargo reruns
            // this script rather than keeping the empty helper.
            let rustlib = root.path().join("sysroot/lib/rustlib");
            for watched in [
                rustlib.join(format!("{arch}-unknown-linux-musl/lib")),
                rustlib.join(host).join("bin/rust-lld"),
            ] {
                assert!(
                    stdout.contains(&format!("cargo:rerun-if-changed={}", watched.display())),
                    "{stdout}"
                );
            }
            assert!(fs::read(&marker).unwrap().is_empty());
        }
    }

    #[cfg(unix)]
    #[test]
    fn macos_cross_build_without_bundled_linker_fails_the_build() {
        use std::{fs, os::unix::fs::PermissionsExt};

        let root = tempfile::tempdir().unwrap();
        let compiler = root.path().join("rustc-without-rust-lld");
        fs::write(
            &compiler,
            format!(
                "#!/bin/sh\nif [ \"$1\" = --print ]; then printf '%s\\n' '{}'; exit 0; fi\nexit 0\n",
                root.path().display()
            ),
        )
        .unwrap();
        fs::set_permissions(&compiler, fs::Permissions::from_mode(0o700)).unwrap();
        let marker = root.path().join("command-authority");
        fs::write(&marker, b"stale executable must not survive").unwrap();
        let output = run_for_macos(root.path(), &compiler, "test-host-triple", "aarch64");
        assert!(!output.status.success(), "{output:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("bundled rust-lld was not found for host test-host-triple"),
            "{stderr}"
        );
        assert!(fs::read(&marker).unwrap().is_empty());
    }

    /// The real cross build: rustc's bundled rust-lld and self-contained musl
    /// runtime produce a static Linux helper for either Mac architecture.
    #[cfg(unix)]
    #[test]
    #[ignore = "requires `rustup target add aarch64-unknown-linux-musl x86_64-unknown-linux-musl`"]
    fn macos_cross_build_embeds_a_static_linux_helper_per_architecture() {
        let rustc =
            std::path::PathBuf::from(option_env!("AIPERF_EVAL_BUILD_RUSTC").unwrap_or("rustc"));
        let version = std::process::Command::new(&rustc)
            .arg("-vV")
            .output()
            .unwrap();
        let version = String::from_utf8(version.stdout).unwrap();
        let host = version
            .lines()
            .find_map(|line| line.strip_prefix("host: "))
            .expect("rustc -vV names its host");
        for arch in ["aarch64", "x86_64"] {
            let root = tempfile::tempdir().unwrap();
            let output = run_for_macos(root.path(), &rustc, host, arch);
            assert!(output.status.success(), "{output:?}");
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(stdout.contains("test result: ok. 1 passed;"), "{stdout}");
            let helper = std::fs::read(root.path().join("command-authority")).unwrap();
            assert!(
                is_static_elf(&helper, arch),
                "{arch} helper is a static ELF"
            );
        }
    }

    fn elf(machine: u16, program_type: u32) -> Vec<u8> {
        let mut bytes = vec![0; 120];
        bytes[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
        bytes[18..20].copy_from_slice(&machine.to_le_bytes());
        bytes[32..40].copy_from_slice(&64_u64.to_le_bytes());
        bytes[54..56].copy_from_slice(&56_u16.to_le_bytes());
        bytes[56..58].copy_from_slice(&1_u16.to_le_bytes());
        bytes[64..68].copy_from_slice(&program_type.to_le_bytes());
        bytes
    }

    #[test]
    fn refuses_loader_and_malformed_program_tables() {
        for (arch, machine) in [("x86_64", 62), ("aarch64", 183)] {
            let valid = elf(machine, 1);
            assert!(is_static_elf(&valid, arch));
            assert!(!is_static_elf(&elf(machine, 3), arch));
            assert!(!is_static_elf(&valid, "unsupported"));
            for end in 0..valid.len() {
                assert!(!is_static_elf(&valid[..end], arch));
            }
            let mut malformed = valid.clone();
            malformed[32..40].copy_from_slice(&u64::MAX.to_le_bytes());
            assert!(!is_static_elf(&malformed, arch));
            for (offset, value) in [(54, 55_u16), (56, 0), (56, u16::MAX), (18, 0)] {
                let mut malformed = valid.clone();
                malformed[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
                assert!(!is_static_elf(&malformed, arch));
            }
        }
    }
}
