// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Read-only image uv and free-space observations.

/// The uv and free-space facts script: the first executable uv among the
/// image `PATH` and the uv installer's default locations, and the free KiB
/// of the container's root filesystem (the daemon's image storage).
pub(super) const FACTS_SCRIPT: &str = r#"set -u
for candidate in "$(command -v uv 2>/dev/null || true)" /root/.local/bin/uv /root/.cargo/bin/uv /usr/local/bin/uv; do
  if [ -n "$candidate" ] && [ -x "$candidate" ]; then
    echo "aiperf-facts:uv_path=$candidate"
    echo "aiperf-facts:uv_version=$("$candidate" --version 2>/dev/null | head -n 1)"
    break
  fi
done
echo "aiperf-facts:available_kib=$(df -Pk / | awk 'NR == 2 { print $4 }')"
echo aiperf-facts:done
"#;

/// The facts script's parsed output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ImageFactsReport {
    /// The uv executable found, with its `--version` line's version token.
    pub uv: Option<(String, Option<String>)>,
    /// Free KiB on the container's root filesystem.
    pub available_kib: u64,
}

/// Parses the facts script's stdout.
pub(super) fn parse_facts(stdout: &str) -> Result<ImageFactsReport, String> {
    let mut uv_path = None;
    let mut uv_version = None;
    let mut available_kib = None;
    let mut is_done = false;
    for line in stdout.lines() {
        let Some(rest) = line.trim().strip_prefix("aiperf-facts:") else {
            continue;
        };
        if rest == "done" {
            is_done = true;
            continue;
        }
        match rest.split_once('=') {
            Some(("uv_path", value)) => uv_path = Some(value.to_owned()),
            Some(("uv_version", value)) => {
                // `uv 0.7.13` or `uv 0.7.13 (hash date)`: the second token.
                uv_version = value.split_whitespace().nth(1).map(str::to_owned);
            }
            Some(("available_kib", value)) => {
                available_kib = Some(
                    value
                        .trim()
                        .parse::<u64>()
                        .map_err(|_| format!("free space is not a count: {value:?}"))?,
                );
            }
            _ => return Err(format!("unexpected facts line {rest:?}")),
        }
    }
    if !is_done {
        return Err("the facts probe did not finish".to_owned());
    }
    Ok(ImageFactsReport {
        uv: uv_path.map(|path| (path, uv_version)),
        available_kib: available_kib.ok_or("the facts probe reported no free space")?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn facts_parse_uv_versions_and_free_space() {
        let facts = parse_facts(
            "aiperf-facts:uv_path=/root/.local/bin/uv\naiperf-facts:uv_version=uv 0.7.13 (abc 2025-06-01)\naiperf-facts:available_kib=1048576\naiperf-facts:done\n",
        )
        .unwrap();
        assert_eq!(
            facts.uv,
            Some(("/root/.local/bin/uv".to_owned(), Some("0.7.13".to_owned())))
        );
        assert_eq!(facts.available_kib, 1_048_576);
        let absent = parse_facts("aiperf-facts:available_kib=5\naiperf-facts:done\n").unwrap();
        assert_eq!(absent.uv, None);
        assert!(parse_facts("aiperf-facts:available_kib=5\n").is_err());
        assert!(parse_facts("aiperf-facts:done\n").is_err());
    }
}
