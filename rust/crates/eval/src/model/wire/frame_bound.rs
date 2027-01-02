// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The byte-accounting rule of this crate's newline-delimited event frame
//! family ([`crate::model::wire::eval_run::event`]).
//!
//! The `SweepEventV2` family keeps an identical copy of [`framed_len`] and
//! [`exceeds_frame_bound`] in `aiperf_core::protocol::runner_v2::framing`. The copy
//! is deliberate: a shared owner would make this crate depend on the config-tier
//! `aiperf_core::protocol`. Change both copies together; the two families must count
//! the terminating LF the same way.
//!
//! A frame's bound counts the single framing LF the writer appends. Every
//! encoder, decoder and bounded reader of the family must measure a payload
//! with [`framed_len`], so a payload an encoder accepts is always a frame the
//! reader delivers. Keeping the `+ 1` here, rather than at each site, is what
//! stops those sites drifting apart.

/// On-the-wire size of a payload of `payload_len` bytes: the payload plus its
/// terminating LF.
#[must_use]
pub(crate) const fn framed_len(payload_len: usize) -> usize {
    payload_len.saturating_add(1)
}

/// Whether a payload of `payload_len` bytes, once framed, exceeds `max_bytes`.
#[must_use]
pub(crate) const fn exceeds_frame_bound(payload_len: usize, max_bytes: usize) -> bool {
    framed_len(payload_len) > max_bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_terminating_lf_counts_against_the_bound() {
        assert!(!exceeds_frame_bound(9, 10));
        assert!(exceeds_frame_bound(10, 10));
        assert_eq!(framed_len(usize::MAX), usize::MAX);
    }
}
