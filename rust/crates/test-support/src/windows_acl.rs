// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Windows ACL fixtures whose denials cannot be bypassed by elevated privileges.

use std::io;
use std::mem::size_of;
use std::path::Path;
use std::process::Command;
use std::ptr;

use windows_sys::Win32::Foundation::{CloseHandle, ERROR_INSUFFICIENT_BUFFER, HANDLE, LUID};
use windows_sys::Win32::Security::{
    CreateRestrictedToken, DISABLE_MAX_PRIVILEGE, DuplicateTokenEx, GetTokenInformation,
    LookupPrivilegeValueW, RevertToSelf, SE_CHANGE_NOTIFY_NAME, SE_PRIVILEGE_ENABLED,
    SecurityImpersonation, TOKEN_DUPLICATE, TOKEN_IMPERSONATE, TOKEN_PRIVILEGES, TOKEN_QUERY,
    TokenImpersonation, TokenPrivileges,
};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken, SetThreadToken};

struct TokenHandle(HANDLE);

impl Drop for TokenHandle {
    fn drop(&mut self) {
        // SAFETY: this guard owns the token handle and closes it exactly once.
        let _ = unsafe { CloseHandle(self.0) };
    }
}

/// Restrict the current test thread to the process identity without elevated privileges.
///
/// The process must not already be impersonating. Drop the guard on this thread
/// to restore the process token before removing the fixture. Traversal remains
/// enabled, matching an ordinary Windows user rather than a backup operator.
pub struct TraverseOnlyImpersonation {
    _token: TokenHandle,
}

impl TraverseOnlyImpersonation {
    /// Duplicate the process token, retain only traversal, and impersonate it.
    ///
    /// # Errors
    /// Returns an operating-system error if token creation or impersonation fails.
    ///
    /// # Panics
    /// Panics if the resulting token does not retain exactly the traversal privilege.
    pub fn new() -> io::Result<Self> {
        fn check(result: i32) -> io::Result<()> {
            if result == 0 {
                Err(io::Error::last_os_error())
            } else {
                Ok(())
            }
        }

        let mut process = ptr::null_mut();
        // SAFETY: the pseudo-handle needs no cleanup, and `process` is a live
        // output pointer for the process-token handle opened here.
        check(unsafe {
            OpenProcessToken(
                GetCurrentProcess(),
                TOKEN_DUPLICATE | TOKEN_QUERY,
                &mut process,
            )
        })?;
        let process = TokenHandle(process);

        let mut impersonation = ptr::null_mut();
        // SAFETY: `process` remains open, optional attributes are absent, and
        // `impersonation` is a live output pointer for the duplicated token.
        check(unsafe {
            DuplicateTokenEx(
                process.0,
                TOKEN_DUPLICATE | TOKEN_IMPERSONATE | TOKEN_QUERY,
                ptr::null(),
                SecurityImpersonation,
                TokenImpersonation,
                &mut impersonation,
            )
        })?;
        let impersonation = TokenHandle(impersonation);

        let mut restricted = ptr::null_mut();
        // DISABLE_MAX_PRIVILEGE removes elevated backup/restore access while
        // retaining the ordinary SeChangeNotifyPrivilege traversal right.
        // SAFETY: all optional SID and privilege arrays are empty, and
        // `restricted` is a live output pointer for the new token.
        check(unsafe {
            CreateRestrictedToken(
                impersonation.0,
                DISABLE_MAX_PRIVILEGE,
                0,
                ptr::null(),
                0,
                ptr::null(),
                0,
                ptr::null(),
                &mut restricted,
            )
        })?;
        let token = TokenHandle(restricted);
        assert_traverse_only_privileges(token.0);

        // SAFETY: a null thread handle selects the current thread, whose new
        // impersonation token remains owned by the returned guard.
        check(unsafe { SetThreadToken(ptr::null(), token.0) })?;
        Ok(Self { _token: token })
    }
}

impl Drop for TraverseOnlyImpersonation {
    fn drop(&mut self) {
        // SAFETY: RevertToSelf has no pointer preconditions and restores the
        // current thread's primary process token.
        assert_ne!(unsafe { RevertToSelf() }, 0, "restore process token");
    }
}

fn assert_traverse_only_privileges(token: HANDLE) {
    let mut length = 0;
    // SAFETY: the null, zero-sized query only requests the required capacity.
    let result =
        unsafe { GetTokenInformation(token, TokenPrivileges, ptr::null_mut(), 0, &mut length) };
    assert_eq!(result, 0, "empty token query must request a buffer");
    assert_eq!(
        io::Error::last_os_error().raw_os_error(),
        Some(ERROR_INSUFFICIENT_BUFFER as i32)
    );
    let mut storage = vec![0_usize; (length as usize).div_ceil(size_of::<usize>())];
    // SAFETY: `storage` is aligned, at least `length` bytes long, and remains
    // live while the returned privilege view is inspected below.
    let result = unsafe {
        GetTokenInformation(
            token,
            TokenPrivileges,
            storage.as_mut_ptr().cast(),
            length,
            &mut length,
        )
    };
    assert_ne!(result, 0, "read restricted token privileges");
    // SAFETY: the successful query initialized a TOKEN_PRIVILEGES header and
    // its reported entries inside the aligned `storage` allocation.
    let privileges = unsafe { &*storage.as_ptr().cast::<TOKEN_PRIVILEGES>() };
    assert_eq!(
        privileges.PrivilegeCount, 1,
        "restricted token must retain only traversal"
    );
    let entry = privileges.Privileges[0];
    let mut traverse = LUID::default();
    // SAFETY: the system name is absent, the privilege name is a static wide
    // string, and `traverse` is a live output pointer.
    let result =
        unsafe { LookupPrivilegeValueW(ptr::null(), SE_CHANGE_NOTIFY_NAME, &mut traverse) };
    assert_ne!(result, 0, "look up traversal privilege");
    assert_eq!(entry.Luid.LowPart, traverse.LowPart);
    assert_eq!(entry.Luid.HighPart, traverse.HighPart);
    assert_ne!(entry.Attributes & SE_PRIVILEGE_ENABLED, 0);
}

/// Replace all explicit/inherited grants with the requested user ACE.
///
/// # Panics
/// Panics if `icacls` fails or the fixture ACL violates the assertion.
pub fn set_acl(path: &Path, user: &str, permissions: &str) {
    let reset = Command::new("icacls")
        .arg(path)
        .arg("/reset")
        .output()
        .expect("reset ACL before scoped grant");
    assert!(
        reset.status.success(),
        "icacls reset failed for {}: {}{}",
        path.display(),
        String::from_utf8_lossy(&reset.stdout),
        String::from_utf8_lossy(&reset.stderr)
    );
    let inherited = Command::new("icacls")
        .arg(path)
        .arg("/inheritance:r")
        .output()
        .expect("remove inherited ACL entries");
    assert!(
        inherited.status.success(),
        "icacls inheritance failed for {}: {}{}",
        path.display(),
        String::from_utf8_lossy(&inherited.stdout),
        String::from_utf8_lossy(&inherited.stderr)
    );
    grant_acl(path, user, permissions, true);
}

/// Add or replace one user grant on an already prepared fixture ACL.
///
/// # Panics
/// Panics if `icacls` fails or the fixture ACL violates the assertion.
pub fn grant_acl(path: &Path, user: &str, permissions: &str, replace: bool) {
    let granted = Command::new("icacls")
        .arg(path)
        .arg(if replace { "/grant:r" } else { "/grant" })
        .arg(format!("{user}:({permissions})"))
        .output()
        .expect("grant ACL entry");
    assert!(
        granted.status.success(),
        "icacls grant failed for {}: {}{}",
        path.display(),
        String::from_utf8_lossy(&granted.stdout),
        String::from_utf8_lossy(&granted.stderr)
    );
}

/// Require every reported fixture ACL entry to name the intended user.
///
/// # Panics
/// Panics if `icacls` fails or the fixture ACL violates the assertion.
pub fn assert_acl_only_user(path: &Path, user: &str) {
    let output = Command::new("icacls")
        .arg(path)
        .output()
        .expect("read effective ACL");
    assert!(
        output.status.success(),
        "icacls read failed for {}: {}{}",
        path.display(),
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8_lossy(&output.stdout);
    let mut entries = 0;
    for line in text
        .lines()
        .map(str::trim)
        .filter(|line| line.contains(":("))
    {
        let principal = line.split(":(").next().unwrap_or_default();
        let normalized = principal.to_ascii_lowercase();
        let expected = user.to_ascii_lowercase();
        assert!(
            normalized == expected || normalized.ends_with(&format!(" {expected}")),
            "unexpected trustee on {}: {text}",
            path.display()
        );
        entries += 1;
    }
    assert!(
        entries > 0,
        "no effective ACL entries on {}",
        path.display()
    );
}
