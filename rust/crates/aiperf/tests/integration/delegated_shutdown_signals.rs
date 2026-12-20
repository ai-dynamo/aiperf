// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real delegation checks for the generic shutdown forwarder and public exit identity.

use std::os::unix::fs::PermissionsExt;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

struct OwnedChild(Child);

impl Drop for OwnedChild {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn delegated_child_receives_the_original_signal_and_parent_preserves_its_exit_identity() {
    use nix::sys::signal::{Signal, kill};
    use nix::unistd::Pid;

    for (signal, name, code) in [(Signal::SIGINT, "INT", 130), (Signal::SIGTERM, "TERM", 143)] {
        let dir = tempfile::tempdir().unwrap();
        let python = dir.path().join("python-fixture");
        let ready = dir.path().join("ready");
        let received = dir.path().join("received");
        std::fs::write(
            &python,
            "#!/bin/sh\n\
             # SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n\
             # SPDX-License-Identifier: Apache-2.0\n\
             if [ \"$2\" = -c ]; then exit 0; fi\n\
             trap 'printf INT > \"$RECEIVED\"; exit 0' INT\n\
             trap 'printf TERM > \"$RECEIVED\"; exit 0' TERM\n\
             printf ready > \"$READY\"\n\
             read -r line\n",
        )
        .unwrap();
        std::fs::set_permissions(&python, std::fs::Permissions::from_mode(0o755)).unwrap();
        let mut child = OwnedChild(
            Command::new(crate::native_executable::binary(env!(
                "CARGO_BIN_EXE_aiperf"
            )))
            .args(["analyze", "ignored-input"])
            .env("AIPERF_PYTHON", &python)
            .env("READY", &ready)
            .env("RECEIVED", &received)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
        );
        let deadline = Instant::now() + Duration::from_secs(10);
        while !ready.exists() {
            assert!(
                child.0.try_wait().unwrap().is_none(),
                "delegation ended before ready"
            );
            assert!(Instant::now() < deadline, "delegation did not become ready");
            std::thread::sleep(Duration::from_millis(10));
        }
        kill(Pid::from_raw(child.0.id() as i32), signal).unwrap();
        let status = loop {
            if let Some(status) = child.0.try_wait().unwrap() {
                break status;
            }
            assert!(
                Instant::now() < deadline,
                "forwarded signal did not end delegation"
            );
            std::thread::sleep(Duration::from_millis(10));
        };
        // The fixture exits 0 after recording the signal: only the parent's override
        // can produce 130/143, rather than merely reflecting a child's nonzero code.
        assert_eq!(status.code(), Some(code), "{signal:?}");
        assert_eq!(std::fs::read_to_string(received).unwrap(), name);
    }
}
