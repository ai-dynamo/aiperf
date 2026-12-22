// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Hosted equivalent of the native parent's generated-agent execution nonce.

use aiperf_core::config::model::dataset::Dataset;
use anyhow::{Context, Result};
use serde_json::Value;

/// Supply the hosted lowering default and return the authoritative profile seed.
pub fn supply_nonce(datasets: &mut Option<Vec<Dataset>>) -> Result<Option<u64>> {
    let Some(Dataset::File(file)) = datasets.as_mut().and_then(|datasets| datasets.first_mut())
    else {
        return Ok(None);
    };
    if file.format.as_deref() != Some("generated_agent") {
        return Ok(None);
    }
    let path = file
        .path
        .as_deref()
        .context("generated_agent requires its profile path")?;
    // Reuse the adapter's bounded, no-follow profile reader and resolved planner;
    // never infer the seed from a second, more permissive TOML interpretation.
    let planner = crate::input::graph_input::load_generated_agent_planner(
        std::path::Path::new(path),
        None,
        None,
    )?;
    let seed = planner.config().seed;
    supply_option(&mut file.options, seed);
    Ok(Some(seed))
}

pub fn supply_option(options: &mut serde_json::Map<String, Value>, seed: u64) {
    // The native CLI parent supplies this required adapter input. Hosted runs
    // have no native parent and must reproduce identities rather than mint a
    // random UUID: absent nonce defaults to UUIDv8(BLAKE3(domain, profile seed
    // LE)[0..16]). An authored nonce, even an invalid one, is left to validation.
    options.entry("execution_nonce").or_insert_with(|| {
        let mut hash = blake3::Hasher::new_derive_key("aiperf.embed.generated-agent-nonce.v1");
        hash.update(&seed.to_le_bytes());
        let mut bytes = [0; 16];
        bytes.copy_from_slice(&hash.finalize().as_bytes()[..16]);
        // Set UUIDv8 and RFC 9562 variant bits without adding a uuid feature.
        bytes[6] = (bytes[6] & 0x0f) | 0x80;
        bytes[8] = (bytes[8] & 0x3f) | 0x80;
        Value::String(uuid::Uuid::from_bytes(bytes).to_string())
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn nonce(seed: u64, authored: Option<&str>) -> String {
        let mut options = json!({});
        if let Some(authored) = authored {
            options["execution_nonce"] = json!(authored);
        }
        supply_option(options.as_object_mut().unwrap(), seed);
        options["execution_nonce"]
            .as_str()
            .expect("lowering supplies nonce")
            .into()
    }

    #[test]
    fn absent_nonce_is_seed_derived_and_reproducible() {
        let first = nonce(7, None);
        assert_eq!(first, nonce(7, None));
        assert_ne!(first, nonce(8, None));
        assert_eq!(uuid::Uuid::parse_str(&first).unwrap().get_version_num(), 8);
    }

    #[test]
    fn authored_nonce_wins_over_the_seed_default() {
        let authored = "12345678-1234-4234-8234-123456789abc";
        assert_eq!(nonce(7, Some(authored)), authored);
        assert_eq!(nonce(8, Some(authored)), authored);
        // Invalid authored identity must survive to native validation.
        assert_eq!(nonce(7, Some("invalid")), "invalid");
    }

    #[test]
    fn lowering_reads_profile_seed_without_inventing_a_run_seed() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("profile.toml");
        std::fs::write(
            &path,
            "schema_version = 5\nseed = 123\n[load]\nnum_sessions = 1\nconcurrent_sessions = 1\n",
        )
        .unwrap();
        let mut datasets = Some(vec![
            serde_json::from_value(json!({
                "type":"file", "format":"generated_agent", "sampling":"sequential",
                "path":path, "options":{}
            }))
            .unwrap(),
        ]);
        assert_eq!(supply_nonce(&mut datasets).unwrap(), Some(123));
        let datasets = datasets.unwrap();
        let Dataset::File(file) = &datasets[0] else {
            panic!("file")
        };
        assert_eq!(file.options["execution_nonce"], nonce(123, None));
    }
}
