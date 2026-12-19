// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Token-only prompt projection contracts.

use super::*;

fn trace(hashes: &[i64], width: u32, length: u32) -> PreparedPrompt {
    PreparedPrompt::Trace {
        namespace: Arc::from("trace-fixture"),
        hashes: Arc::from(hashes),
        block_tokens: NonZeroU32::new(width).unwrap(),
        input_tokens: length,
        format: "mooncake_trace".into(),
    }
}

#[test]
fn equal_hash_prefixes_expand_identically_and_last_block_truncates() {
    let full = trace(&[42, 17], 4, 8).expand();
    let short = trace(&[42, 17], 4, 6).expand();
    assert_eq!(short.ids.len(), 6);
    assert_eq!(&full.ids[..6], &*short.ids);
    assert_ne!(&full.ids[..4], &full.ids[4..]);
    assert_eq!(full.provenance.identity, PromptIdentity::Authored);
    assert!(
        matches!(full.provenance.source, PromptSource::TraceHashIds { block_tokens, .. } if block_tokens.get() == 4)
    );
}

fn first_token_collision() -> (i64, i64) {
    // Search the deterministic 32-bit first-token space, not an injected
    // fake collision. The full two-token blocks differ for these ids.
    let mut seen = BTreeMap::new();
    let mut pair = None;
    for hash in 0..300_000_i64 {
        let token = block("trace-fixture", hash, 1)[0];
        if let Some(previous) = seen.insert(token, hash) {
            pair = Some((previous, hash));
            break;
        }
    }
    pair.expect("fixture range contains a real first-token collision")
}

#[test]
fn one_short_tail_does_not_shorten_unrelated_full_width_identities() {
    let (a, b) = first_token_collision();
    assert_ne!(block("trace-fixture", a, 4), block("trace-fixture", b, 4));
    let count = (b + 1).max(50_000);
    let full: Vec<_> = (0..count).collect();
    let first_tokens: std::collections::BTreeSet<_> = full
        .iter()
        .map(|hash| block("trace-fixture", *hash, 1)[0])
        .collect();
    let tail = (count..count + 100)
        .find(|hash| !first_tokens.contains(&block("trace-fixture", *hash, 1)[0]))
        .expect("fixture contains an unrelated one-token tail");
    let mut registry = TraceIdentities::default();
    registry
        .register(&trace(&full, 4, u32::try_from(count * 4).unwrap()))
        .unwrap();
    // The final block is one token, but neither colliding full-width id is short.
    registry.register(&trace(&[0, tail], 4, 5)).unwrap();
    println!("full_width_hashes={count} first_token_collision=({a},{b}) tail={tail}");
    registry
        .validate()
        .expect("distinct full blocks and an unrelated short tail must prepare");
}

#[test]
fn unequal_ids_colliding_only_after_truncation_fail_closed() {
    let (a, b) = first_token_collision();
    assert_ne!(block("trace-fixture", a, 2), block("trace-fixture", b, 2));
    let mut registry = TraceIdentities::default();
    registry.register(&trace(&[a], 2, 2)).unwrap();
    registry.register(&trace(&[b], 2, 1)).unwrap();
    let error = registry.validate().unwrap_err();
    // EmbedError preserves its stage-only Display; diagnostics live in source.
    let error = std::error::Error::source(&error).unwrap().to_string();
    assert!(error.contains("trace-fixture"), "{error}");
    assert!(error.contains(&a.to_string()), "{error}");
    assert!(error.contains(&b.to_string()), "{error}");
    assert!(error.contains("1-token"), "{error}");
}

#[test]
fn equal_length_truncated_identities_colliding_in_phase_one_fail_closed() {
    let (a, b) = first_token_collision();
    let mut registry = TraceIdentities::default();
    registry.register(&trace(&[a], 2, 1)).unwrap();
    registry.register(&trace(&[b], 2, 1)).unwrap();
    let error = registry.validate().unwrap_err();
    let detail = std::error::Error::source(&error).unwrap().to_string();
    assert!(detail.contains(&a.to_string()), "{detail}");
    assert!(detail.contains(&b.to_string()), "{detail}");
}

#[test]
fn identical_hashes_are_not_collisions_and_bad_geometry_is_refused() {
    let mut registry = TraceIdentities::default();
    registry.register(&trace(&[9, 9], 4, 6)).unwrap();
    registry.validate().unwrap();
    assert!(registry.register(&trace(&[9], 4, 5)).is_err());
}
