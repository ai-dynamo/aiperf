// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Interval-driven paired content/program publication, independent of trie windows.

use std::{cell::RefCell, rc::Rc};

use aiperf_core::segment_store::{
    LayeredSegmentBuilder, layered::StoreProgramSnapshot, program::ProgramBuilder,
};

/// Publishes the run's shared content and program writers atomically.
pub struct FreezeScheduler {
    builder: Rc<RefCell<LayeredSegmentBuilder>>,
    programs: Rc<RefCell<ProgramBuilder>>,
    interval_ns: i64,
}

impl FreezeScheduler {
    /// Construct a scheduler over the paired writers.
    #[must_use]
    pub fn new(
        builder: Rc<RefCell<LayeredSegmentBuilder>>,
        programs: Rc<RefCell<ProgramBuilder>>,
        interval_ns: i64,
    ) -> Self {
        Self {
            builder,
            programs,
            interval_ns: interval_ns.max(1),
        }
    }

    /// Configured tick interval in nanoseconds.
    #[must_use]
    pub const fn interval_ns(&self) -> i64 {
        self.interval_ns
    }

    /// Publish both owners; failure leaves both writers unchanged.
    pub fn tick(&self) -> aiperf_core::segment_store::error::SegmentResult<StoreProgramSnapshot> {
        self.builder
            .borrow_mut()
            .freeze_with_programs(&mut self.programs.borrow_mut())
    }

    /// Publish any partial final window under the same atomic contract.
    pub fn flush(&self) -> aiperf_core::segment_store::error::SegmentResult<StoreProgramSnapshot> {
        self.tick()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::segment_store::{
        ContentKind, SegmentStore,
        program::{ByteView, PromptItem, TranscriptVisitor, visit_transcript},
    };

    struct Wires(
        Vec<Vec<u8>>,
        std::sync::Arc<aiperf_core::segment_store::LayeredSegmentStore>,
    );
    impl TranscriptVisitor for Wires {
        fn wire(
            &mut self,
            _: ContentKind,
            view: ByteView,
        ) -> aiperf_core::segment_store::error::SegmentResult<()> {
            self.0.push(self.1.bytes(view)?.to_vec());
            Ok(())
        }
        fn trace_hash_ids(
            &mut self,
            _: &[i64],
            _: usize,
        ) -> aiperf_core::segment_store::error::SegmentResult<()> {
            panic!("unexpected test case")
        }
    }

    #[test]
    fn cross_layer_prefix_is_published_and_pins_both_owners() {
        let builder = Rc::new(RefCell::new(LayeredSegmentBuilder::new()));
        let programs = Rc::new(RefCell::new(ProgramBuilder::default()));
        let scheduler = FreezeScheduler::new(builder.clone(), programs.clone(), 10);
        let first = builder.borrow_mut().intern_raw(b"first").unwrap();
        let root = programs
            .borrow_mut()
            .node(
                None,
                &[PromptItem::Transcript(first)],
                0,
                0,
                &*builder.borrow(),
            )
            .unwrap();
        let old = scheduler.tick().unwrap();
        let second = builder.borrow_mut().intern_raw(b"second").unwrap();
        let tail = programs
            .borrow_mut()
            .node(
                Some(root),
                &[PromptItem::Transcript(second)],
                0,
                0,
                &*builder.borrow(),
            )
            .unwrap();
        let pair = scheduler.flush().unwrap();
        assert_eq!(
            pair.programs.min_reachable_layer(tail).unwrap(),
            first.layer()
        );
        let mut wires = Wires(Vec::new(), pair.store.clone());
        visit_transcript(&pair.programs, tail, pair.store.as_ref(), &mut wires).unwrap();
        assert_eq!(wires.0, [b"first".to_vec(), b"second".to_vec()]);
        let frontier = builder.borrow().write_layer();
        builder
            .borrow_mut()
            .evict_with_programs(&mut programs.borrow_mut(), frontier)
            .unwrap();
        assert!(programs.borrow().arena().node(root).is_err());
        assert!(old.programs.node(root).is_ok());
        assert!(old.store.node(first).is_some());
        assert!(pair.programs.node(tail).is_ok());
    }

    #[test]
    fn callback_failure_rolls_back_content_and_program_roots() {
        let mut builder = LayeredSegmentBuilder::new();
        let mut programs = ProgramBuilder::default();
        let result: Result<(), &'static str> = builder.try_transaction(|builder| {
            programs.try_transaction(|programs| {
                let content = builder.intern_raw(b"uncommitted").unwrap();
                programs
                    .node(None, &[PromptItem::Transcript(content)], 0, 0, builder)
                    .unwrap();
                let _published = builder.freeze_with_programs(programs).unwrap();
                Err("callback rejected")
            })
        });
        assert_eq!(result, Err("callback rejected"));
        let pair = builder.freeze_with_programs(&mut programs).unwrap();
        assert_eq!(pair.store.len(), 0);
        assert!(pair.programs.is_empty());
    }
}
