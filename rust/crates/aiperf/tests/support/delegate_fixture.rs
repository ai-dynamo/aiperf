// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Test-owned executable interpreter fixtures.

use std::path::PathBuf;

/// Write an executable script and leave it ready for exec: the contents
/// are fsynced and the handle closed before the mode is set, so the
/// kernel never answers a subsequent exec with ETXTBSY ("Text file
/// busy") because a writer still holds the file open.
pub(super) fn write_executable_script(path: &std::path::Path, script: &str) {
    use std::io::Write as _;
    {
        let mut file = std::fs::File::create(path).unwrap();
        file.write_all(script.as_bytes()).unwrap();
        file.sync_all().unwrap();
    }
    // Executability is a unix mode bit; on Windows the spawn resolves by
    // extension/PATHEXT and `os::unix::fs::PermissionsExt` does not exist,
    // so the mode set must be cfg-gated for the lib-test build to compile.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let mut perms = std::fs::metadata(path).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(path, perms).unwrap();
    }
}

/// Create a process-scoped directory for the named native fixture.
///
/// The name is keyed on the PID, which the OS reuses, and the fixtures
/// *append* to files in here (the signal-mask recorder writes `masks` with
/// `>>`). A directory left by an earlier run whose PID we happened to inherit
/// therefore doubles every count the tests assert, so start from empty.
pub(super) fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "aiperf-delegate-test-{tag}-{}-{}",
        std::process::id(),
        line!()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}
