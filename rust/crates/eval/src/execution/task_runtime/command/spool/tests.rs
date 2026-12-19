// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Actual sink-error classification does not create command disposition evidence.

#[cfg(unix)]
use super::*;

#[cfg(unix)]
#[test]
fn optional_resource_loss_discards_partial_bytes_without_requesting_stop() {
    let mut optional = RawStdout::new(true).unwrap();
    use std::os::unix::fs::MetadataExt;
    assert_eq!(
        optional.file.as_ref().unwrap().metadata().unwrap().nlink(),
        0
    );
    assert!(optional.push(b"private prefix"));
    assert!(optional.record_error(&std::io::Error::from_raw_os_error(libc::ENOSPC)));
    assert_eq!(optional.error, Some(TaskCaptureError::Unavailable));
    assert!(optional.file.is_none());
    assert!(optional.push(b"later original CLI output"));
    assert_eq!(optional.error, Some(TaskCaptureError::Unavailable));

    let mut mandatory = RawStdout::new(false).unwrap();
    assert!(!mandatory.record_error(&std::io::Error::from_raw_os_error(libc::ENOSPC)));
    assert!(!mandatory.push(b"unavailable mandatory archive"));
}

#[cfg(unix)]
#[test]
fn unclassified_boundary_errors_never_become_optional_absence() {
    for code in [libc::EACCES, libc::ELOOP, libc::EBADF, libc::ENOENT] {
        let mut output = RawStdout::new(true).unwrap();
        assert!(!output.record_error(&std::io::Error::from_raw_os_error(code)));
        assert_eq!(
            output.error,
            Some(TaskCaptureError::Runtime(TaskRuntimeError::Transport))
        );
        assert!(!output.push(b"not qualified"));
    }
    let mut output = RawStdout::new(true).unwrap();
    assert!(!output.record_error(&std::io::Error::other("ENOSPC")));
    assert_eq!(
        output.error,
        Some(TaskCaptureError::Runtime(TaskRuntimeError::Transport))
    );
}
