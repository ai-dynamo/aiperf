// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Deterministic hash allocation for the KV-cache prefix model.
//!
//! Deterministic hash-id allocation — no RNG, pure arithmetic. Layout:
//! `L1: [0..L1_blocks)`, `L1.5: [L1_blocks + group*group_blocks ..]`,
//! `L2+L3: [session_region_base + session_index*session_blocks ..]`.

use crate::authoring_tools::synthesize::config::CacheLayerConfig;

// Layout floors. The reference layout reserves 1000 groups x 200 blocks and
// 4000 blocks per session; these are lower bounds so the default hash-id
// layout is byte-identical, and each region grows to fit larger configs
// instead of rejecting them.
const MIN_GROUP_BLOCKS: i64 = 200;
const MIN_GROUPS: i64 = 1_000;
const MIN_SESSION_BLOCKS: i64 = 4_000;

/// Reserved `(groups, blocks_per_group)` extent of the L1.5 hash-id region.
/// Also consumed by the simulation dashboard to classify blocks.
pub fn group_layout(config: &CacheLayerConfig, block_size: i64) -> (i64, i64) {
    let l15_blocks = div_ceil(config.layer1_5_tokens, block_size.max(1));
    (
        MIN_GROUPS.max(config.layer1_5_groups.num_groups),
        MIN_GROUP_BLOCKS.max(l15_blocks),
    )
}

/// Allocates deterministic hash IDs for the layered prefix model.
pub struct PrefixAllocator {
    block_size: i64,
    l1_blocks: i64,
    l15_blocks: i64,
    prefix_blocks: i64,
    prefix_tokens: i64,
    session_region_base: i64,
    group_blocks: i64,
    session_blocks: i64,
}

impl PrefixAllocator {
    pub fn new(
        config: &CacheLayerConfig,
        block_size: i64,
        max_prompt_tokens: i64,
    ) -> anyhow::Result<Self> {
        if block_size <= 0 {
            anyhow::bail!("block_size must be > 0");
        }
        let l1_blocks = div_ceil(config.layer1_tokens, block_size);
        let l15_blocks = div_ceil(config.layer1_5_tokens, block_size);
        let (groups, group_blocks) = group_layout(config, block_size);
        let session_blocks = MIN_SESSION_BLOCKS.max(div_ceil(max_prompt_tokens, block_size));
        let prefix_blocks = l1_blocks
            .checked_add(l15_blocks)
            .ok_or_else(|| anyhow::anyhow!("shared prefix block count exceeds i64"))?;
        let prefix_tokens = prefix_blocks
            .checked_mul(block_size)
            .ok_or_else(|| anyhow::anyhow!("shared prefix token span exceeds i64"))?;
        let session_region_base = l1_blocks
            .checked_add(
                groups
                    .checked_mul(group_blocks)
                    .ok_or_else(|| anyhow::anyhow!("shared prefix layout exceeds i64"))?,
            )
            .ok_or_else(|| anyhow::anyhow!("shared prefix layout exceeds i64"))?;

        Ok(Self {
            block_size,
            l1_blocks,
            l15_blocks,
            prefix_blocks,
            prefix_tokens,
            session_region_base,
            group_blocks,
            session_blocks,
        })
    }

    /// Token span reserved by whole L1 and L1.5 prefix blocks.
    pub fn prefix_tokens(&self) -> i64 {
        self.prefix_tokens
    }

    fn group_base(&self, group_id: i64) -> i64 {
        self.l1_blocks + group_id * self.group_blocks
    }

    fn session_base(&self, session_index: i64) -> anyhow::Result<i64> {
        // `session_blocks` is derived from the authored `max_prompt_tokens`, so
        // it can be large enough that a later session's offset overflows i64.
        // Checked rather than wrapping into another session's hash-id region.
        session_index
            .checked_mul(self.session_blocks)
            .and_then(|offset| self.session_region_base.checked_add(offset))
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "session {session_index} at {} blocks per session does not fit the hash-id region",
                    self.session_blocks
                )
            })
    }

    fn l1_ids(&self, used: i64) -> Vec<i64> {
        (0..used).collect()
    }

    fn l15_ids(&self, group_id: i64, used: i64) -> Vec<i64> {
        let base = self.group_base(group_id);
        (base..base + used).collect()
    }

    /// Generate the full `hash_ids` array for a turn.
    pub fn turn_hash_ids(
        &self,
        session_index: i64,
        group_id: i64,
        input_length: i64,
        prev_session_ids: Option<&[i64]>,
    ) -> anyhow::Result<Vec<i64>> {
        let total_blocks = if input_length > 0 {
            div_ceil(input_length, self.block_size)
        } else {
            0
        };
        let l1_used = self.l1_blocks.min(total_blocks);
        let mut result = self.l1_ids(l1_used);

        let remaining = total_blocks - l1_used;
        if remaining <= 0 {
            return Ok(result);
        }

        let l15_used = self.l15_blocks.min(remaining);
        let l15 = self.l15_ids(group_id, l15_used);
        result.extend_from_slice(&l15);

        let session_needed = (remaining - l15_used).max(0);
        if session_needed == 0 {
            return Ok(result);
        }

        if session_needed > self.session_blocks {
            anyhow::bail!(
                "input_length={input_length} needs {session_needed} session blocks, exceeding the {} reserved per session (derived from max_prompt_tokens)",
                self.session_blocks
            );
        }
        let base = self.session_base(session_index)?;
        let end = base
            .checked_add(session_needed)
            .ok_or_else(|| anyhow::anyhow!("session {session_index} hash-id range exceeds i64"))?;

        let session: Vec<i64> = match prev_session_ids {
            None => (base..end).collect(),
            Some(prev) => {
                let new_blocks = session_needed - prev.len() as i64;
                if new_blocks > 0 {
                    let next_id = if prev.is_empty() {
                        base
                    } else {
                        prev[prev.len() - 1].checked_add(1).ok_or_else(|| {
                            anyhow::anyhow!(
                                "session {session_index} continuation hash-id exceeds i64"
                            )
                        })?
                    };
                    let next_end = next_id.checked_add(new_blocks).ok_or_else(|| {
                        anyhow::anyhow!("session {session_index} continuation range exceeds i64")
                    })?;
                    let mut s = prev.to_vec();
                    s.extend(next_id..next_end);
                    s
                } else {
                    prev[..session_needed as usize].to_vec()
                }
            }
        };
        result.extend_from_slice(&session);
        Ok(result)
    }

    /// Extract session-owned IDs after the shared L1 and L1.5 prefixes.
    pub fn extract_session_ids(&self, hash_ids: &[i64]) -> Vec<i64> {
        if (hash_ids.len() as i64) <= self.prefix_blocks {
            return Vec::new();
        }
        hash_ids[self.prefix_blocks as usize..].to_vec()
    }
}

fn div_ceil(a: i64, b: i64) -> i64 {
    if a <= 0 {
        0
    } else {
        a / b + i64::from(a % b != 0)
    }
}

#[cfg(test)]
mod tests {
    use super::PrefixAllocator;
    use crate::authoring_tools::synthesize::config::SessionDistributionConfig;

    #[test]
    fn rejects_session_and_continuation_range_endpoint_overflow() {
        let config = SessionDistributionConfig::from_value(&serde_json::json!({
            "block_size": 1,
            "cache": {
                "layer1_tokens": 0,
                "layer1_5_tokens": 0,
            },
        }))
        .expect("JSON config must parse");
        let allocator = PrefixAllocator::new(&config.cache, 1, i64::MAX - 200_000)
            .expect("base layout is representable");
        assert_eq!(allocator.session_base(1).unwrap(), i64::MAX);
        let error = allocator.turn_hash_ids(1, 0, 1, None).unwrap_err();
        assert!(error.to_string().contains("hash-id range exceeds i64"));
        for previous in [i64::MAX, i64::MAX - 1] {
            let error = allocator
                .turn_hash_ids(0, 0, 2, Some(&[previous]))
                .unwrap_err();
            assert!(error.to_string().contains("continuation"));
        }
        assert_eq!(
            allocator.turn_hash_ids(0, 0, 2, None).unwrap(),
            vec![200_000, 200_001]
        );
    }

    #[test]
    fn rejects_shared_prefix_token_span_overflow() {
        let config = SessionDistributionConfig::from_value(&serde_json::json!({
            "block_size": i64::MAX,
            "cache": {
                "layer1_tokens": 1,
                "layer1_5_tokens": 1,
            },
        }))
        .expect("JSON config must parse");

        let result =
            PrefixAllocator::new(&config.cache, config.block_size, config.max_prompt_tokens);
        assert!(result.is_err(), "must reject overflow");
        let error = result.err().expect("overflow must produce an error");

        assert!(error.to_string().contains("shared prefix token span"));
    }
}
