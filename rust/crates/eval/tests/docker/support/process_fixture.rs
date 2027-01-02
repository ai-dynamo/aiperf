// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Atomic executable publication for the actual provider process proof.

use std::{path::Path, process::Command};

/// Publishes a complete shim from a separate process. No writable script
/// descriptor exists in this multithreaded test process, so sibling spawns
/// cannot inherit one and keep the executable inode text-busy after close.
/// Renaming alone would not prevent that inherited-descriptor race.
#[cfg(unix)]
pub(crate) fn write_executable_shim(path: &Path, contents: &str) {
    use std::io::Write as _;
    use std::process::Stdio;

    let staging = path.with_extension(format!("staging-{}", std::process::id()));
    let mut command = Command::new("/bin/sh");
    command
        .args([
            "-c",
            "cat > \"$1\" && chmod 755 \"$1\" && mv -f \"$1\" \"$2\"",
            "publish-shim",
        ])
        .arg(&staging)
        .arg(path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = aiperf_eval::docker::process_probe::spawn_host_command_retried(&mut command)
        .expect("spawn shim publisher");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(contents.as_bytes())
        .expect("send shim contents");
    let output = child.wait_with_output().expect("reap shim publisher");
    assert!(output.status.success(), "shim publication: {output:?}");
}
