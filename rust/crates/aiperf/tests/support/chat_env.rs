// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared test-owned chat environment serialization and restoration.

pub(crate) static CHAT_ENV_GUARD: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub(crate) struct ChatEnvRestore(&'static str, Option<std::ffi::OsString>);

impl ChatEnvRestore {
    pub(crate) fn set(var: &'static str, value: &str) -> Self {
        let restore = Self::unset(var);
        unsafe { std::env::set_var(var, value) };
        restore
    }

    pub(crate) fn unset(var: &'static str) -> Self {
        let previous = std::env::var_os(var);
        unsafe { std::env::remove_var(var) };
        Self(var, previous)
    }
}

impl Drop for ChatEnvRestore {
    fn drop(&mut self) {
        unsafe {
            match &self.1 {
                Some(value) => std::env::set_var(self.0, value),
                None => std::env::remove_var(self.0),
            }
        }
    }
}
