// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Which corpus conversation each newly started session executes.
//!
//! Under controller-owned routing the controller owns the run's one dataset
//! sampler, exactly as a single-process run owns its run-scoped sampler: every
//! new session — on the run-wide cursor and on any `user_centric` population —
//! draws the next conversation from one shared [`ConversationDraw`]. Worker
//! groups resolve the drawn index as a plain sampleable position and apply no
//! sampler policy of their own.
//!
//! A drawn index addresses the corpus's sampleable conversations in order
//! (`0..conversations`). The registered samplers pick by index and never read
//! conversation content, so a sampler built over `0..conversations` with the
//! run's sampler root replays the same stream a local run's sampler draws over
//! its sampleable view.

use std::cell::RefCell;
use std::rc::Rc;

use anyhow::{Result, anyhow, bail};

use aiperf_core::rng::RngRoot;
use aiperf_workloads::dataset::{RandomSampler, Sampler, ShuffleSampler};

/// Draws the corpus index of each newly started session.
pub trait ConversationDraw {
    /// The sampleable-corpus index the next new session executes.
    fn next_conversation(&mut self) -> u64;

    /// Align the shared sampler for one complete pass after earlier-phase draws.
    fn start_full_pass(&mut self) -> Result<()> {
        Ok(())
    }
}

/// One draw stream shared by every cursor of a run.
pub type SharedConversationDraw = Rc<RefCell<dyn ConversationDraw>>;

/// Corpus order with wraparound: draw `d` executes conversation
/// `d % conversations`. Allocation-free over any corpus size.
pub struct PositionDraw {
    next: u64,
    conversations: u64,
}

impl PositionDraw {
    /// A sequential walk over `conversations` conversations (at least one).
    #[must_use]
    pub fn new(conversations: u64) -> Self {
        Self {
            next: 0,
            conversations: conversations.max(1),
        }
    }
}

impl ConversationDraw for PositionDraw {
    fn next_conversation(&mut self) -> u64 {
        let draw = self.next;
        self.next = self.next.wrapping_add(1);
        draw % self.conversations
    }
}

/// A seeded dataset sampler replayed over the corpus indices.
pub struct SamplerDraw {
    sampler: Box<dyn Sampler>,
}

impl SamplerDraw {
    /// Wrap `sampler`, whose resident positions are corpus indices.
    #[must_use]
    pub fn new(sampler: Box<dyn Sampler>) -> Self {
        Self { sampler }
    }
}

impl ConversationDraw for SamplerDraw {
    fn next_conversation(&mut self) -> u64 {
        self.sampler.next() as u64
    }

    fn start_full_pass(&mut self) -> Result<()> {
        self.sampler
            .start_full_pass(None)
            .map_err(|error| anyhow!(error))
    }
}

/// How a run draws conversations, decided at admission and built when the
/// issuer starts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CorpusDrawPlan {
    /// Corpus order: the `sequential` sampler, and whole-trace graph runs
    /// (whose worker groups draw their own template from the dispatch ordinal).
    Position,
    /// A seeded sampler strategy, replayed from the run's sampler root.
    Sampled {
        /// Registered sampler strategy (`shuffle` or `random`).
        strategy: String,
        /// The root the run's local sampler would be built from.
        root: RngRoot,
    },
}

impl CorpusDrawPlan {
    /// The plan for a corpus composed with `strategy`, sampled from `root`.
    pub fn for_strategy(strategy: &str, root: RngRoot) -> Result<Self> {
        let strategy = strategy.to_ascii_lowercase();
        match strategy.as_str() {
            "sequential" => Ok(Self::Position),
            "shuffle" | "random" => Ok(Self::Sampled { strategy, root }),
            other => bail!(
                "controller-owned routing replays the registered `sequential`, `shuffle`, and \
                 `random` samplers; this corpus samples {other:?}"
            ),
        }
    }

    /// Build the draw stream over `conversations` sampleable conversations.
    pub fn build(&self, conversations: u64) -> Result<SharedConversationDraw> {
        let draw: SharedConversationDraw = match self {
            Self::Position => Rc::new(RefCell::new(PositionDraw::new(conversations))),
            Self::Sampled { strategy, root } => {
                let indices: Vec<usize> = (0..usize::try_from(conversations.max(1))?).collect();
                let sampler: Box<dyn Sampler> = match strategy.as_str() {
                    "shuffle" => Box::new(ShuffleSampler::new(indices, *root)?),
                    "random" => Box::new(RandomSampler::new(indices, *root)?),
                    other => bail!("no replayable sampler is registered as {other:?}"),
                };
                Rc::new(RefCell::new(SamplerDraw::new(sampler)))
            }
        };
        Ok(draw)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draws(draw: &SharedConversationDraw, count: usize) -> Vec<u64> {
        (0..count)
            .map(|_| draw.borrow_mut().next_conversation())
            .collect()
    }

    #[test]
    fn position_draw_walks_the_corpus_in_order_and_wraps() {
        let draw = CorpusDrawPlan::Position.build(3).unwrap();
        assert_eq!(draws(&draw, 7), vec![0, 1, 2, 0, 1, 2, 0]);
    }

    /// The controller's replay must equal a local sampler over the same
    /// sampleable view: the samplers pick by index, so a sampler over
    /// `0..n` names the index of what the local sampler picks over the view.
    #[test]
    fn a_shuffle_draw_replays_the_local_sampler_over_any_positions() {
        let root = RngRoot::new(Some(42));
        let plan = CorpusDrawPlan::for_strategy("shuffle", root).unwrap();
        let draw = plan.build(5).unwrap();
        let positions = vec![10usize, 11, 13, 17, 19];
        let mut local = ShuffleSampler::new(positions.clone(), root).unwrap();
        for index in draws(&draw, 15) {
            assert_eq!(positions[index as usize], local.next());
        }
    }

    #[test]
    fn a_random_draw_replays_the_local_sampler_over_any_positions() {
        let root = RngRoot::new(Some(7));
        let plan = CorpusDrawPlan::for_strategy("random", root).unwrap();
        let draw = plan.build(4).unwrap();
        let positions = vec![3usize, 5, 8, 9];
        let mut local = RandomSampler::new(positions.clone(), root).unwrap();
        for index in draws(&draw, 20) {
            assert_eq!(positions[index as usize], local.next());
        }
    }

    #[test]
    fn a_shuffle_full_pass_covers_the_corpus_after_warmup() {
        let draw = CorpusDrawPlan::for_strategy("shuffle", RngRoot::new(Some(19)))
            .unwrap()
            .build(5)
            .unwrap();
        let warmup = draws(&draw, 3);
        draw.borrow_mut().start_full_pass().unwrap();
        let pass = draws(&draw, 5);
        assert_eq!(
            pass.iter()
                .copied()
                .collect::<std::collections::BTreeSet<_>>(),
            (0..5).collect()
        );
        assert_eq!(&pass[2..], warmup.as_slice());
    }

    #[test]
    fn a_shuffle_draw_reshuffles_each_epoch_rather_than_repeating_the_first() {
        let plan = CorpusDrawPlan::for_strategy("shuffle", RngRoot::new(Some(3))).unwrap();
        let draw = plan.build(8).unwrap();
        let first = draws(&draw, 8);
        let mut sorted = first.clone();
        sorted.sort_unstable();
        assert_eq!(
            sorted,
            (0..8).collect::<Vec<_>>(),
            "an epoch is a permutation"
        );
        let epochs: Vec<Vec<u64>> = (0..4).map(|_| draws(&draw, 8)).collect();
        assert!(
            epochs.iter().any(|epoch| *epoch != first),
            "later epochs reshuffle"
        );
    }

    #[test]
    fn an_unreplayable_strategy_is_named() {
        let error = CorpusDrawPlan::for_strategy("weighted", RngRoot::new(None)).unwrap_err();
        assert!(error.to_string().contains("weighted"), "{error:#}");
    }
}
