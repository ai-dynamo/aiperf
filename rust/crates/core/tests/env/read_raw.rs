// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use aiperf_core::env::{read_raw, read_raw_os};

const WIDGET_COUNT_VAR: &str = "AIPERF_ENV_TEST_WIDGET_COUNT";
const WIDGET_NAME_VAR: &str = "AIPERF_ENV_TEST_WIDGET_NAME";

static ENV_GUARD: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn clear() {
    unsafe { std::env::remove_var(WIDGET_COUNT_VAR) };
    unsafe { std::env::remove_var(WIDGET_NAME_VAR) };
}

#[test]
fn read_raw_distinguishes_unset_from_empty() {
    let _guard = ENV_GUARD
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    clear();
    assert_eq!(read_raw(WIDGET_COUNT_VAR).unwrap(), None);
    unsafe { std::env::set_var(WIDGET_COUNT_VAR, "") };
    assert_eq!(read_raw(WIDGET_COUNT_VAR).unwrap(), Some(String::new()));
    clear();
}

#[test]
fn read_raw_os_returns_none_when_unset() {
    let _guard = ENV_GUARD
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    clear();
    assert_eq!(read_raw_os(WIDGET_NAME_VAR), None);
}

#[test]
fn read_raw_os_returns_a_normal_value() {
    let _guard = ENV_GUARD
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    clear();
    unsafe { std::env::set_var(WIDGET_NAME_VAR, "/some/path") };
    assert_eq!(
        read_raw_os(WIDGET_NAME_VAR),
        Some(std::ffi::OsString::from("/some/path"))
    );
    clear();
}

#[cfg(unix)]
#[test]
fn read_raw_os_preserves_a_non_unicode_value() {
    use std::os::unix::ffi::OsStringExt;

    let _guard = ENV_GUARD
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    clear();
    let non_unicode = std::ffi::OsString::from_vec(vec![0x66, 0x6f, 0x80, 0x6f]);
    unsafe { std::env::set_var(WIDGET_NAME_VAR, &non_unicode) };
    // `read_raw` would reject this value as non-Unicode; `read_raw_os` must
    // return it byte-for-byte so path-typed call sites keep working.
    assert!(read_raw(WIDGET_NAME_VAR).is_err());
    assert_eq!(read_raw_os(WIDGET_NAME_VAR), Some(non_unicode));
    clear();
}
