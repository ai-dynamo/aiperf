// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Pure bounded thread-group status fixture shared by synthetic and physical proofs.

/// Evaluate the original bounded status and fresh-open liveness rule.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub(crate) fn thread_group_survives_from<R: std::io::Read>(
    mut open_status: impl FnMut() -> std::io::Result<R>,
) -> bool {
    use std::io::Read;
    let mut read_status = || {
        let Ok(file) = open_status() else {
            return true;
        };
        let mut bytes = Vec::new();
        if file.take(1_048_577).read_to_end(&mut bytes).is_err() {
            return true;
        }
        if bytes.len() > 1_048_576 {
            return true;
        }
        let Ok(text) = std::str::from_utf8(&bytes) else {
            return true;
        };
        let Some(line) = text.lines().find(|line| line.starts_with("Threads:")) else {
            return true;
        };
        let Ok(threads) = line["Threads:".len()..].trim().parse::<u32>() else {
            return true;
        };
        let Some(state) = text
            .lines()
            .find(|line| line.starts_with("State:"))
            .and_then(|line| line["State:".len()..].split_ascii_whitespace().next())
            .filter(|state| state.len() == 1)
        else {
            return true;
        };
        !matches!(state, "Z" | "X") || threads > 1
    };
    read_status() || read_status()
}
