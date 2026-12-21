// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A shared, growable segment catalog for lazily planned trees.
//!
//! [`LayeredSegmentBuilder`] is a `&mut self` writer: it can add and remove
//! layers, but it cannot be handed to a reader as `Arc<dyn SegmentStore>`
//! because [`SegmentStore::node`] borrows its view from `&self`. Lazy
//! planning needs exactly that — a store that grows and shrinks while the
//! graph executor reads it — so the writer must be reached through a scope
//! closure at each read instead of being held as a trait object.
//!
//! [`SegmentCatalog`] is that seam. It owns the content builder and the
//! program builder together, so removing one tree's layer purges the programs
//! that name it in the same step ([`LayeredSegmentBuilder::remove_layer_with_programs`]).
//! [`SegmentCatalog::with_store`] hands a caller a `&dyn SegmentStore` for the
//! duration of a closure; the closure must return owned data, because a
//! [`NodeView`](crate::segment_store::segment::NodeView) borrows from the store and cannot
//! outlive it. It reaches the writer's own view, so it takes the writer lock
//! and is for inspection, not for the trace path.
//!
//! A reader that must hold a store across `.await` points — the graph
//! executor, which materializes a whole trace — instead takes
//! [`SegmentCatalog::published_snapshot`] and keeps it for the trace. The
//! snapshot pins the layers published when it was taken; a layer removed later
//! is released when the last snapshot naming it drops. The
//! [`SegmentCatalog::generation`] counter lets such a reader skip re-snapshotting
//! when nothing changed, with one atomic load and no lock.
//!
//! Such a reader never takes the writer lock. Lowering a tree holds it for the
//! whole of that tree's tokenization and content synthesis, and a
//! thread-per-core worker takes its snapshot at trace start, so a reader that
//! reached for the writer lock would stall a trace behind the tree being
//! lowered. The published pair lives in its own cell instead, refreshed by each
//! mutation while the writer lock is held, so taking a snapshot is a short read
//! of that cell rather than a wait on the writer.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, RwLock};

use crate::segment_store::error::{SegmentError, SegmentResult};
use crate::segment_store::layered::{LayeredSegmentBuilder, LayeredSegmentStore};
use crate::segment_store::program::ProgramBuilder;
use crate::segment_store::segment::SegmentStore;

/// The catalog's two builders, held under one lock.
///
/// Content and program views are published, sealed and removed together, so
/// they share a single lock: a caller can never reach one writer without the
/// other, and there is no acquisition order to invert.
struct Writers {
    store: LayeredSegmentBuilder,
    programs: ProgramBuilder,
}

/// A shared, growable content and program catalog.
///
/// Cloning shares one underlying builder pair. Every method takes `&self` and
/// locks internally, so the catalog can be carried beside an immutable
/// [`SegmentStore`](crate::segment_store::segment::SegmentStore) snapshot and mutated while
/// the executor reads.
#[derive(Clone)]
pub struct SegmentCatalog {
    writers: Arc<Mutex<Writers>>,
    /// Advanced by every mutation, while the writer lock is held.
    generation: Arc<AtomicU64>,
    /// The published layers, with the generation they were published at.
    ///
    /// A reader takes this cell, never the writer lock, so a lowering that is
    /// filling the open write layer cannot stall a trace start. Every mutation
    /// refreshes it from the writer state it left behind, so the pair is always
    /// one the writer published, and the generation in it is the one that state
    /// reflects rather than whatever the counter has since reached.
    published: Arc<RwLock<(u64, Arc<LayeredSegmentStore>)>>,
}

impl Default for SegmentCatalog {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for SegmentCatalog {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SegmentCatalog")
            .finish_non_exhaustive()
    }
}

impl SegmentCatalog {
    /// An empty catalog with an unsealed base.
    #[must_use]
    pub fn new() -> Self {
        Self {
            writers: Arc::new(Mutex::new(Writers {
                store: LayeredSegmentBuilder::new(),
                programs: ProgramBuilder::default(),
            })),
            generation: Arc::new(AtomicU64::new(0)),
            published: Arc::new(RwLock::new((0, Arc::new(LayeredSegmentStore::default())))),
        }
    }

    /// Copy the current catalog into an independent writer/cursor owner.
    ///
    /// Published immutable content and program layers remain shared. Later
    /// publication, removal and generation changes affect only the new catalog.
    /// A lazy source mutates its catalog while it runs, so every participant
    /// that can run one takes its own fork before it starts publishing trees.
    pub fn fork(&self) -> SegmentResult<Self> {
        let writers = self.lock_writers()?;
        let store = writers.store.clone();
        let snapshot = Arc::new(store.published_snapshot());
        Ok(Self {
            writers: Arc::new(Mutex::new(Writers {
                store,
                programs: writers.programs.clone(),
            })),
            generation: Arc::new(AtomicU64::new(0)),
            published: Arc::new(RwLock::new((0, snapshot))),
        })
    }

    /// A counter that advances whenever the catalog may have changed.
    ///
    /// Equal generations mean an earlier [`Self::published_snapshot`] is still
    /// current, so a reader can keep it without taking a lock.
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    /// An immutable snapshot of the published content layers, with the
    /// generation it reflects.
    ///
    /// The open write layer is excluded, so this never observes a tree that is
    /// still being lowered. The snapshot pins the layers it names until it
    /// drops, which is what keeps an in-flight trace's content readable after
    /// its layer is removed from the catalog.
    ///
    /// This reads the published cell, not the writer lock, so it returns while
    /// a lowering holds that lock. The pair is refreshed by each mutation while
    /// the writer lock is held, so the generation it carries is the one the
    /// snapshot reflects and not a newer one the counter has since reached —
    /// a reader that cached a newer generation against an older store would
    /// skip the re-snapshot that would have shown it the layer it needs.
    pub fn published_snapshot(&self) -> SegmentResult<(u64, Arc<LayeredSegmentStore>)> {
        // A poisoned writer lock means a writer panicked mid-publish, so the
        // catalog is torn and every later operation fails closed. The cell
        // itself is not poisoned by that panic — a mutation refreshes it only
        // after its work succeeds — so the writers lock is what carries the
        // poison here.
        if self.writers.is_poisoned() {
            return Err(SegmentError::CatalogPoisoned);
        }
        let published = self
            .published
            .read()
            .map_err(|_| SegmentError::CatalogPoisoned)?;
        Ok(published.clone())
    }

    /// Record a mutation: advance the generation and refresh the published pair
    /// from the writer state the caller left behind.
    ///
    /// Callers hold the writer lock, so the pair a reader observes is always one
    /// the writer published, never a half-updated one. A mutation that fails
    /// partway does not reach this, which is safe: the pair a reader already
    /// holds is an immutable snapshot of an earlier state and stays internally
    /// consistent whatever the builder does afterwards, and the caller that saw
    /// the failure aborts the run.
    fn advance(&self, store: &LayeredSegmentBuilder) -> SegmentResult<()> {
        let generation = self.generation.fetch_add(1, Ordering::AcqRel) + 1;
        let snapshot = Arc::new(store.published_snapshot());
        let mut published = self
            .published
            .write()
            .map_err(|_| SegmentError::CatalogPoisoned)?;
        *published = (generation, snapshot);
        Ok(())
    }

    /// Pin every published layer as the run-lifetime base and make later
    /// layers private, so each later layer can be removed on its own.
    ///
    /// Publishes the open content and program layers together first, then
    /// seals the program builder to the same frontier, which
    /// [`Self::remove_layer`] requires.
    pub fn seal_base(&self) -> SegmentResult<u32> {
        let mut writers = self.lock_writers()?;
        // Split the guard once: a `MutexGuard` derefs to `Writers`, so two
        // field borrows taken through it would each reborrow the whole guard.
        let Writers { store, programs } = &mut *writers;
        store.freeze_with_programs(programs)?;
        let frontier = store.seal_base()?;
        programs.seal_base(frontier)?;
        self.advance(store)?;
        Ok(frontier)
    }

    /// Publish the open content and program layers together and return the
    /// content layer's ordinal, or `None` when the layer was empty and so
    /// consumed no ordinal.
    pub fn publish_layer(&self) -> SegmentResult<Option<u32>> {
        let mut writers = self.lock_writers()?;
        let Writers { store, programs } = &mut *writers;
        let ordinal = store.write_layer();
        store.freeze_with_programs(programs)?;
        let published = (store.write_layer() > ordinal).then_some(ordinal);
        self.advance(store)?;
        Ok(published)
    }

    /// Remove one tree's layer and the program views that name it, in one
    /// step, keeping the pinned base and every other live layer.
    ///
    /// Both builders must have sealed the same base frontier.
    pub fn remove_layer(&self, ordinal: u32) -> SegmentResult<()> {
        let mut writers = self.lock_writers()?;
        let Writers { store, programs } = &mut *writers;
        store.remove_layer_with_programs(programs, ordinal)?;
        self.advance(store)
    }

    /// Read the content store for the duration of `read`.
    ///
    /// The closure receives a borrowed `&dyn SegmentStore`; it must return
    /// owned data, because a [`NodeView`](crate::segment_store::segment::NodeView) borrows
    /// from the store and cannot outlive this call.
    pub fn with_store<R>(&self, read: impl FnOnce(&dyn SegmentStore) -> R) -> SegmentResult<R> {
        let writers = self.lock_writers()?;
        Ok(read(&writers.store))
    }

    /// Mutate the content and program builders together for the duration of
    /// `write`.
    ///
    /// This is the only way to reach both writers, and they share one lock, so
    /// a caller cannot reach one without the other or nest them in a
    /// divergent order.
    pub fn with_pair<R>(
        &self,
        write: impl FnOnce(&mut LayeredSegmentBuilder, &mut ProgramBuilder) -> R,
    ) -> SegmentResult<R> {
        let mut writers = self.lock_writers()?;
        let Writers { store, programs } = &mut *writers;
        let value = write(store, programs);
        // The closure may publish or drop layers, so a reader must re-snapshot:
        // the pair is rebuilt from the state the closure left behind.
        self.advance(store)?;
        Ok(value)
    }

    /// Lock both builders, failing closed on a poisoned lock.
    ///
    /// A poisoned lock means a writer panicked while holding it, so the
    /// builders' layers may be half-updated. Reusing them could publish a torn
    /// layer whose content and program views disagree — a failure that would
    /// be silent, because the executor would read the torn layer as valid.
    /// There is no recovery that preserves the invariant, so the poison is
    /// reported instead of swallowed.
    fn lock_writers(&self) -> SegmentResult<MutexGuard<'_, Writers>> {
        self.writers
            .lock()
            .map_err(|_| SegmentError::CatalogPoisoned)
    }
}

#[cfg(test)]
mod catalog_tests {
    use super::*;
    use crate::segment_store::program::PromptItem;
    use std::time::Duration;

    /// A layer added through the catalog is readable through `with_store`, and
    /// removing it makes its handles unreachable while the base and another
    /// live layer stay readable.
    #[test]
    fn a_catalog_removes_one_layer_and_keeps_the_rest_readable() {
        let catalog = SegmentCatalog::new();
        let (system, base_root) = catalog
            .with_pair(|store, programs| {
                let system = store.intern_raw(br#"{"role":"system","content":"shared"}"#)?;
                let root = programs.node(None, &[PromptItem::Transcript(system)], 0, 0, &*store)?;
                Ok::<_, SegmentError>((system, root))
            })
            .unwrap()
            .unwrap();
        let frontier = catalog.seal_base().unwrap();
        assert!(frontier > 0);
        assert!(catalog.seal_base().is_err(), "the base seals once");

        // Two trees, each in its own private layer over the shared base.
        let tree = |text: &[u8]| {
            let (layer, own, root) = catalog
                .with_pair(|store, programs| {
                    let layer = store.write_layer();
                    let own = store.intern_raw(text)?;
                    let root = programs.node(
                        Some(base_root),
                        &[PromptItem::Transcript(own)],
                        0,
                        0,
                        &*store,
                    )?;
                    Ok::<_, SegmentError>((layer, own, root))
                })
                .unwrap()
                .unwrap();
            let published = catalog.publish_layer().unwrap().unwrap();
            assert_eq!(published, layer);
            (layer, own, root)
        };
        let (removed_layer, removed, removed_root) = tree(br#"{"role":"user","content":"a"}"#);
        let (kept_layer, kept, kept_root) = tree(br#"{"role":"user","content":"b"}"#);
        assert_ne!(removed_layer, kept_layer);

        catalog.remove_layer(removed_layer).unwrap();

        // The writer cannot reach the removed content or program.
        catalog
            .with_store(|store| {
                assert!(store.node(removed).is_none());
                assert!(store.node(system).is_some());
                assert!(store.node(kept).is_some());
            })
            .unwrap();
        catalog
            .with_pair(|_, programs| {
                assert!(programs.arena().node(removed_root).is_err());
                assert!(programs.arena().node(base_root).is_ok());
                assert!(programs.arena().node(kept_root).is_ok());
            })
            .unwrap();

        // The base and the removed layer are both refused.
        assert!(catalog.remove_layer(frontier).is_err());
        assert!(catalog.remove_layer(removed_layer).is_err());
    }

    /// A published snapshot excludes the open write layer, advances with every
    /// mutation, and keeps a later-removed layer readable until it drops, while
    /// a snapshot taken after the removal cannot reach it.
    #[test]
    fn a_published_snapshot_pins_its_layers_and_excludes_open_content() {
        let catalog = SegmentCatalog::new();
        let base = catalog
            .with_pair(|store, _| store.intern_raw(br#"{"role":"system","content":"base"}"#))
            .unwrap()
            .unwrap();
        catalog.seal_base().unwrap();

        let tree = catalog
            .with_pair(|store, _| store.intern_raw(br#"{"role":"user","content":"tree"}"#))
            .unwrap()
            .unwrap();
        let (open_generation, open) = catalog.published_snapshot().unwrap();
        assert!(open.node(base).is_some());
        assert!(
            open.node(tree).is_none(),
            "a snapshot never sees content that is still being written"
        );
        let layer = catalog.publish_layer().unwrap().unwrap();
        assert!(catalog.generation() > open_generation);

        let (published_generation, pinned) = catalog.published_snapshot().unwrap();
        assert_eq!(published_generation, catalog.generation());
        assert!(pinned.node(tree).is_some());

        catalog.remove_layer(layer).unwrap();
        assert!(catalog.generation() > published_generation);
        assert!(
            pinned.node(tree).is_some(),
            "an earlier snapshot keeps the removed layer readable until it drops"
        );
        let (_, after) = catalog.published_snapshot().unwrap();
        assert!(after.node(tree).is_none());
        assert!(after.node(base).is_some());
    }

    /// A reader takes its snapshot while a writer holds the writer lock.
    ///
    /// Lowering a tree holds that lock for the whole of the tree's tokenization
    /// and content synthesis, and a thread-per-core worker takes its snapshot at
    /// trace start, so a reader that reached for the writer lock would stall a
    /// trace behind the tree being lowered. The writer here holds the lock until
    /// the reader has answered; the bound is a deadlock guard, so a reader that
    /// does reach for the writer lock fails this test rather than hanging the
    /// suite.
    ///
    /// The reader waits for the writer to signal from *inside* the locked
    /// closure before it snapshots. Without that handshake the reader can win
    /// the race outright: it snapshots the published base, sends its answer, and
    /// the writer collects that already-queued answer the moment it takes the
    /// lock. That schedule satisfies every assertion here even if
    /// `published_snapshot` regressed to acquiring the writer lock, so the
    /// handshake — not the spawn order — is what makes the test discriminating.
    #[test]
    fn a_reader_snapshots_while_a_writer_holds_the_writer_lock() {
        const DEADLOCK_GUARD: Duration = Duration::from_secs(10);
        let catalog = SegmentCatalog::new();
        let base = catalog
            .with_pair(|store, _| store.intern_raw(br#"{"role":"system","content":"base"}"#))
            .unwrap()
            .unwrap();
        catalog.seal_base().unwrap();
        let (acquired_tx, acquired_rx) = std::sync::mpsc::channel::<()>();
        let (snapshot_tx, snapshot_rx) = std::sync::mpsc::channel::<bool>();

        std::thread::scope(|scope| {
            let writer = {
                let catalog = catalog.clone();
                scope.spawn(move || {
                    catalog
                        .with_pair(|store, _| {
                            // Sent from inside the locked closure, so the reader
                            // cannot proceed until the writer lock is held.
                            acquired_tx
                                .send(())
                                .expect("the reader waits for the writer lock");
                            let reached = snapshot_rx.recv_timeout(DEADLOCK_GUARD);
                            assert!(
                                reached.is_ok(),
                                "the reader did not reach its snapshot while the writer lock \
                                 was held"
                            );
                            assert!(
                                reached.unwrap(),
                                "the snapshot taken under the held writer lock reads the \
                                 published base"
                            );
                            store.intern_raw(br#"{"role":"user","content":"open"}"#)
                        })
                        .unwrap()
                })
            };
            let reader = {
                let catalog = catalog.clone();
                scope.spawn(move || {
                    acquired_rx
                        .recv_timeout(DEADLOCK_GUARD)
                        .expect("the writer takes its lock");
                    let reached = catalog
                        .published_snapshot()
                        .map(|(_, store)| store.node(base).is_some())
                        .unwrap_or(false);
                    let _ = snapshot_tx.send(reached);
                })
            };
            reader.join().unwrap();
            // The writer's own result: `with_pair` returns the closure's value,
            // which is the interned node, so the join value is a `Result` too.
            writer.join().unwrap().unwrap();
        });
    }

    /// The pinned base layer is never removable, so a run-lifetime shared
    /// prefix survives every tree's release.
    #[test]
    fn a_catalog_never_removes_the_pinned_base() {
        let catalog = SegmentCatalog::new();
        let shared = catalog
            .with_pair(|store, _| store.intern_raw(br#"{"role":"system","content":"base"}"#))
            .unwrap()
            .unwrap();
        let frontier = catalog.seal_base().unwrap();
        assert!(catalog.remove_layer(frontier).is_err());
        catalog
            .with_store(|store| assert!(store.node(shared).is_some()))
            .unwrap();
    }

    /// Removal before the base is sealed is refused rather than silently
    /// dropping a layer the base still depends on.
    #[test]
    fn a_catalog_refuses_removal_before_the_base_is_sealed() {
        let catalog = SegmentCatalog::new();
        let layer = catalog.with_pair(|store, _| store.write_layer()).unwrap();
        assert!(catalog.remove_layer(layer).is_err());
    }

    /// A writer that panics while holding the lock leaves a possibly torn
    /// builder behind, so every later catalog operation fails closed instead
    /// of publishing a layer whose content and programs disagree.
    #[test]
    fn a_poisoned_catalog_fails_closed() {
        let catalog = SegmentCatalog::new();
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = catalog.with_pair(|_, _| panic!("writer panicked mid-publish"));
        }));
        assert!(panicked.is_err(), "the writer panicked");

        for error in [
            catalog.with_store(|_| ()).unwrap_err(),
            catalog.with_pair(|_, _| ()).unwrap_err(),
            catalog.seal_base().unwrap_err(),
            catalog.publish_layer().unwrap_err(),
            catalog.remove_layer(1).unwrap_err(),
            catalog.published_snapshot().unwrap_err(),
        ] {
            assert!(
                matches!(error, SegmentError::CatalogPoisoned),
                "expected a poison failure, got {error:?}"
            );
        }
    }
}
