// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Conversation sampling strategies.
//!
//! Sampling preserves replacement and wraparound semantics while consuming
//! the configured native or Python-compatible [`aiperf_core::rng`] streams.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::model::distributed::{ModuloWorkerGroupPartition, WorkerGroupPartition};
use aiperf_core::registry::registry_id::RegistryId;
use aiperf_core::registry::registry_option::Capability;
use aiperf_core::registry::registry_option::CapabilityRequirement;
use aiperf_core::registry::registry_option::ConstraintSubject;
use aiperf_core::registry::registry_option::OptionConstraint;
use aiperf_core::registry::registry_option::RegistryCapabilityProjection;
use aiperf_core::registry::registry_option::RegistryCategory;
use aiperf_core::registry::registry_option::RegistryComponentId;
use aiperf_core::registry::registry_option::RegistryConstraintSet;
use aiperf_core::registry::registry_option::RegistryProjectionError;
use aiperf_core::registry::registry_option::RegistrySubject;
use aiperf_core::rng::namespace::{DATASET_SAMPLER_RANDOM, DATASET_SAMPLER_SHUFFLE};
use aiperf_core::rng::{ConfiguredRandomGenerator, RandomGenerator, RngRoot};

use crate::dataset::error::{DatasetError, Result};
use crate::dataset::runtime_dataset::ResidentDatasetView;

/// Original authored position of one conversation in a resident dataset.
pub type ResidentPosition = usize;

/// Stateful source of resident conversation positions.
pub trait Sampler {
    /// Return the next selected resident position, recycling indefinitely.
    fn next(&mut self) -> ResidentPosition;

    /// Advance the sampler's internal state by one draw without materializing the
    /// position. [`PartitionedSampler`] uses it to consume draws this worker group
    /// does not own.
    ///
    /// The advance MUST be state-identical to one [`Self::next`] call so
    /// partitioned draw ordering stays byte-exact.
    fn advance(&mut self) {
        let _ = self.next();
    }

    /// The selected resident position at an absolute corpus position, without
    /// stepping the ordinary [`Self::next`] cursor.
    ///
    /// `Some` only when this strategy can replay a stable seeded draw sequence,
    /// so that `at_position(i)` equals the `i`th [`Self::next`] of a fresh
    /// sampler for every `i`. That semantic stability is what lets `W` worker
    /// threads each draw their own subset of one global sequence with no
    /// cross-thread coordination.
    ///
    /// The default is `None`: a strategy without stable replay must fall back to
    /// its ordinary stateful draw rather than approximate one.
    fn at_position(&self, _position: u64) -> Option<ResidentPosition> {
        None
    }

    /// Align the next full corpus pass to cover every position exactly once.
    ///
    /// `position` is the absolute draw cursor for position-addressed sources;
    /// stateful sources pass `None`. Sequential sampling needs no adjustment,
    /// and random sampling is refused by the full-pass admission boundary.
    fn start_full_pass(&mut self, _position: Option<u64>) -> Result<()> {
        Ok(())
    }
}

/// Whether a normalized built-in strategy implements finite one-pass coverage.
/// Custom strategies fail closed until they provide equivalent alignment semantics.
pub fn supports_full_pass_sampling(strategy: &str) -> bool {
    RegistryId::new(strategy).is_ok_and(|id| matches!(id.as_str(), "sequential" | "shuffle"))
}

/// Factory for one named sampler strategy.
pub trait SamplerFactory: Send + Sync {
    /// Stable registration name.
    fn name(&self) -> &str;

    /// Pure option-validation capabilities declared by this strategy.
    fn option_capabilities(&self) -> &'static [Capability] {
        &[]
    }

    /// Construct fresh sampler state over selected resident positions.
    fn create(&self, view: &ResidentDatasetView, root: RngRoot) -> Result<Box<dyn Sampler>>;
}

/// Factory for uniform random sampling with replacement.
#[derive(Debug, Clone, Copy, Default)]
pub struct RandomSamplerFactory;

impl SamplerFactory for RandomSamplerFactory {
    fn name(&self) -> &str {
        "random"
    }

    fn create(&self, view: &ResidentDatasetView, root: RngRoot) -> Result<Box<dyn Sampler>> {
        Ok(Box::new(RandomSampler::new(
            view.selected_positions().collect(),
            root,
        )?))
    }
}

crate::register_sampler!(crate::dataset::SamplerRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::dataset::BuiltinSamplersMarker>(),
    origin: crate::dataset::DeclarationOrigin {
        module: module_path!(),
        implementation: "RandomSamplerFactory",
    },
    id: "random",
    register: |registry| registry.register_declared("random", RandomSamplerFactory),
});

/// Factory for insertion-order sampling with wraparound.
#[derive(Debug, Clone, Copy, Default)]
pub struct SequentialSamplerFactory;

impl SamplerFactory for SequentialSamplerFactory {
    fn name(&self) -> &str {
        "sequential"
    }

    fn option_capabilities(&self) -> &'static [Capability] {
        &[Capability::StableSequentialReplay]
    }

    fn create(&self, view: &ResidentDatasetView, _root: RngRoot) -> Result<Box<dyn Sampler>> {
        Ok(Box::new(SequentialSampler::new(
            view.selected_positions().collect(),
        )?))
    }
}

crate::register_sampler!(crate::dataset::SamplerRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::dataset::BuiltinSamplersMarker>(),
    origin: crate::dataset::DeclarationOrigin {
        module: module_path!(),
        implementation: "SequentialSamplerFactory",
    },
    id: "sequential",
    register: |registry| registry.register_declared("sequential", SequentialSamplerFactory),
});

/// Factory for shuffle-without-replacement sampling.
#[derive(Debug, Clone, Copy, Default)]
pub struct ShuffleSamplerFactory;

impl SamplerFactory for ShuffleSamplerFactory {
    fn name(&self) -> &str {
        "shuffle"
    }

    fn create(&self, view: &ResidentDatasetView, root: RngRoot) -> Result<Box<dyn Sampler>> {
        Ok(Box::new(ShuffleSampler::new(
            view.selected_positions().collect(),
            root,
        )?))
    }
}

crate::register_sampler!(crate::dataset::SamplerRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::dataset::BuiltinSamplersMarker>(),
    origin: crate::dataset::DeclarationOrigin {
        module: module_path!(),
        implementation: "ShuffleSamplerFactory",
    },
    id: "shuffle",
    register: |registry| registry.register_declared("shuffle", ShuffleSamplerFactory),
});

/// Extensible name-to-factory registry used to honor loader sampling policy.
#[derive(Clone, Default)]
pub struct SamplerRegistry {
    factories: HashMap<RegistryId, Arc<dyn SamplerFactory>>,
}

impl SamplerRegistry {
    /// Create an empty strategy registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Register the native random, sequential, and shuffle strategies.
    pub fn with_builtin_strategies() -> Result<Self> {
        let mut registry = Self::new();
        registry.register_builtin_strategies()?;
        Ok(registry)
    }

    /// Register the native random, sequential, and shuffle strategies into an
    /// existing registry. Shared by [`Self::with_builtin_strategies`] and the
    /// built-in sampler `AIPerfExtension` so both compose the identical set.
    pub fn register_builtin_strategies(&mut self) -> Result<()> {
        crate::dataset::BuiltinSamplers::apply(self)
    }

    /// Register one factory, rejecting duplicate normalized names.
    pub fn register(&mut self, factory: impl SamplerFactory + 'static) -> Result<()> {
        let id = RegistryId::new(factory.name()).map_err(|_| {
            DatasetError::Validation("sampler strategy registration name cannot be empty".into())
        })?;
        if self.factories.contains_key(&id) {
            return Err(DatasetError::Validation(format!(
                "duplicate sampler strategy {:?}",
                id.as_str()
            )));
        }
        self.factories.insert(id, Arc::new(factory));
        Ok(())
    }

    /// Register a sampler declaration after verifying its declared identity.
    pub fn register_declared(
        &mut self,
        declared_id: &str,
        factory: impl SamplerFactory + 'static,
    ) -> Result<()> {
        let declared_id = RegistryId::new(declared_id).map_err(|_| {
            DatasetError::Validation("sampler declaration ID cannot be empty".into())
        })?;
        let factory_id = RegistryId::new(factory.name()).map_err(|_| {
            DatasetError::Validation("sampler strategy registration name cannot be empty".into())
        })?;
        if declared_id != factory_id {
            return Err(DatasetError::Validation(format!(
                "sampler declaration {declared_id:?} does not match registration {:?}",
                factory.name()
            )));
        }
        self.register(factory)
    }

    /// Construct fresh state for a named strategy.
    pub fn create(
        &self,
        name: &str,
        view: &ResidentDatasetView,
        root: RngRoot,
    ) -> Result<Box<dyn Sampler>> {
        let id = RegistryId::new(name)
            .map_err(|_| DatasetError::Validation(format!("unknown sampler strategy {name:?}")))?;
        self.factories
            .get(id.as_str())
            .ok_or_else(|| {
                let mut available = self
                    .factories
                    .keys()
                    .map(RegistryId::as_str)
                    .collect::<Vec<_>>();
                available.sort();
                DatasetError::Validation(format!(
                    "unknown sampler strategy {name:?}; registered strategies: {}",
                    available.join(", ")
                ))
            })?
            .create(view, root)
    }

    /// Registered strategy names, sorted for deterministic listing.
    pub fn names(&self) -> Vec<&str> {
        let mut names: Vec<&str> = self.factories.keys().map(RegistryId::as_str).collect();
        names.sort_unstable();
        names
    }

    /// Project one selected sampler's pure option-validation capabilities.
    pub fn option_capability_projection(&self, name: &str) -> Result<RegistryCapabilityProjection> {
        let id = RegistryId::new(name)
            .map_err(|_| DatasetError::Validation(format!("unknown sampler strategy {name:?}")))?;
        let factory = self.factories.get(id.as_str()).ok_or_else(|| {
            DatasetError::Validation(format!("unknown sampler strategy {name:?}"))
        })?;
        Ok(RegistryCapabilityProjection::new(
            RegistrySubject::new(
                RegistryCategory::Sampler,
                RegistryComponentId::new(factory.name()).map_err(|_| {
                    DatasetError::Validation("sampler registration ID is invalid".into())
                })?,
            ),
            factory.option_capabilities().iter().cloned(),
        ))
    }
}

/// Return sampler-owned semantic option constraints.
pub fn sampler_option_constraints()
-> std::result::Result<RegistryConstraintSet, RegistryProjectionError> {
    RegistryConstraintSet::new(
        RegistryCategory::Sampler,
        vec![OptionConstraint::requires_when_present(
            crate::planning::canonical_option("phase.fixed_schedule"),
            ConstraintSubject::Selected(RegistryCategory::Sampler),
            CapabilityRequirement::StableSequentialReplay,
            crate::planning::registry_rule("sampler.fixed_schedule_replay.v1"),
        )],
    )
}

fn validate_positions(positions: Vec<ResidentPosition>) -> Result<Vec<ResidentPosition>> {
    if positions.is_empty() {
        Err(DatasetError::EmptySampler)
    } else {
        Ok(positions)
    }
}

/// Uniform random sampling with replacement.
pub struct RandomSampler {
    positions: Vec<ResidentPosition>,
    rng: ConfiguredRandomGenerator,
    root: RngRoot,
    position_replay: RefCell<Option<(ConfiguredRandomGenerator, u64)>>,
    position_last: RefCell<Option<(u64, ResidentPosition)>>,
}

impl RandomSampler {
    /// Construct from selected resident positions and a run root seed.
    pub fn new(positions: Vec<ResidentPosition>, root: RngRoot) -> Result<Self> {
        Ok(Self {
            positions: validate_positions(positions)?,
            rng: root.derive_generator(DATASET_SAMPLER_RANDOM),
            root,
            position_replay: RefCell::new(None),
            position_last: RefCell::new(None),
        })
    }
}

impl Sampler for RandomSampler {
    #[expect(
        clippy::expect_used,
        reason = "invariant: the constructor rejects an empty position list"
    )]
    fn next(&mut self) -> ResidentPosition {
        *self
            .rng
            .choice(&self.positions)
            .expect("constructor rejects an empty sampler")
    }

    fn advance(&mut self) {
        // Mirror `next`'s single rng draw exactly.
        let _ = self.rng.choice(&self.positions);
    }

    #[expect(
        clippy::expect_used,
        reason = "invariant: the constructor rejects an empty position list"
    )]
    fn at_position(&self, position: u64) -> Option<ResidentPosition> {
        // A seedless root deliberately produces fresh entropy for every child
        // generator, so it cannot identify one stable global sequence. Seeded
        // runs replay the established stream from its root and return exactly
        // the draw a stateful sampler makes at this absolute position.
        self.root.0?;
        if let Some((last_position, selected)) = self.position_last.borrow().as_ref()
            && *last_position == position
        {
            return Some(*selected);
        }
        let mut replay = self.position_replay.borrow_mut();
        let (mut rng, mut next) = replay.take().unwrap_or_else(|| {
            (
                self.root
                    .derive_generator::<ConfiguredRandomGenerator>("dataset.sampler.random"),
                0,
            )
        });
        if position < next {
            rng = self
                .root
                .derive_generator::<ConfiguredRandomGenerator>("dataset.sampler.random");
            next = 0;
        }
        while next < position {
            let _ = rng
                .choice(&self.positions)
                .expect("constructor rejects an empty sampler");
            next += 1;
        }
        let selected = *rng
            .choice(&self.positions)
            .expect("constructor rejects an empty sampler");
        *replay = Some((rng, next.saturating_add(1)));
        drop(replay);
        *self.position_last.borrow_mut() = Some((position, selected));
        Some(selected)
    }
}

/// Insertion-order sampling with indefinite wraparound.
pub struct SequentialSampler {
    positions: Vec<ResidentPosition>,
    index: usize,
}

impl SequentialSampler {
    /// Construct from selected resident positions.
    pub fn new(positions: Vec<ResidentPosition>) -> Result<Self> {
        Ok(Self {
            positions: validate_positions(positions)?,
            index: 0,
        })
    }
}

impl Sampler for SequentialSampler {
    fn next(&mut self) -> ResidentPosition {
        if self.index == self.positions.len() {
            self.index = 0;
        }
        let position = self.positions[self.index];
        self.index += 1;
        position
    }

    fn advance(&mut self) {
        if self.index == self.positions.len() {
            self.index = 0;
        }
        self.index += 1;
    }

    fn at_position(&self, position: u64) -> Option<ResidentPosition> {
        // Wraparound is the same recycle rule `next` applies; the constructor
        // rejects an empty corpus, so the modulus is non-zero.
        let index = (position % self.positions.len() as u64) as usize;
        Some(self.positions[index])
    }
}

/// Shuffle-without-replacement sampling, reshuffled after every complete cycle.
type ShufflePositionReplay = (Vec<ResidentPosition>, usize, ConfiguredRandomGenerator, u64);

/// One full-pass alignment and the state needed to replay forward from it.
/// Checkpoints are retained per phase, never per draw, so long runs use
/// O(corpus × alignments) memory rather than O(total draws).
#[derive(Clone)]
struct ShuffleFullPassCheckpoint {
    next: u64,
    positions: Vec<ResidentPosition>,
    index: usize,
    rng: ConfiguredRandomGenerator,
    last_selected: Option<ResidentPosition>,
}

impl ShuffleFullPassCheckpoint {
    fn advance_to(&mut self, position: u64) {
        while self.next < position {
            if self.index == self.positions.len() {
                self.rng.shuffle(&mut self.positions);
                self.index = 0;
            }
            self.last_selected = Some(self.positions[self.index]);
            self.index += 1;
            self.next += 1;
        }
    }
}

/// Forward replay of the stateful sampler after one or more full-pass
/// realignments. Backward queries clone the nearest checkpoint and leave the
/// current forward state untouched.
struct ShuffleFullPassReplay {
    checkpoints: Vec<ShuffleFullPassCheckpoint>,
    current: ShuffleFullPassCheckpoint,
}

pub struct ShuffleSampler {
    positions: Vec<ResidentPosition>,
    initial_positions: Vec<ResidentPosition>,
    index: usize,
    rng: ConfiguredRandomGenerator,
    root: RngRoot,
    position_replay: RefCell<Option<ShufflePositionReplay>>,
    position_last: RefCell<Option<(u64, ResidentPosition)>>,
    /// Continuous absolute replay across position-addressed full passes.
    full_pass_replay: RefCell<Option<ShuffleFullPassReplay>>,
}

impl ShuffleSampler {
    /// Construct from selected resident positions and shuffle the first cycle immediately.
    pub fn new(positions: Vec<ResidentPosition>, root: RngRoot) -> Result<Self> {
        let mut positions = validate_positions(positions)?;
        let initial_positions = positions.clone();
        let mut rng: ConfiguredRandomGenerator = root.derive_generator(DATASET_SAMPLER_SHUFFLE);
        rng.shuffle(&mut positions);
        Ok(Self {
            positions,
            initial_positions,
            index: 0,
            rng,
            root,
            position_replay: RefCell::new(None),
            position_last: RefCell::new(None),
            full_pass_replay: RefCell::new(None),
        })
    }
}

impl Sampler for ShuffleSampler {
    fn next(&mut self) -> ResidentPosition {
        if self.index == self.positions.len() {
            self.rng.shuffle(&mut self.positions);
            self.index = 0;
        }
        let position = self.positions[self.index];
        self.index += 1;
        position
    }

    fn advance(&mut self) {
        if self.index == self.positions.len() {
            self.rng.shuffle(&mut self.positions);
            self.index = 0;
        }
        self.index += 1;
    }

    fn at_position(&self, position: u64) -> Option<ResidentPosition> {
        self.root.0?;
        {
            let mut full_pass = self.full_pass_replay.borrow_mut();
            if let Some(replay) = full_pass.as_mut()
                && replay
                    .checkpoints
                    .first()
                    .is_some_and(|first| position >= first.next)
            {
                let selected = if position >= replay.current.next {
                    replay.current.advance_to(position.checked_add(1)?);
                    replay.current.last_selected?
                } else {
                    let mut checkpoint = replay
                        .checkpoints
                        .iter()
                        .rev()
                        .find(|checkpoint| checkpoint.next <= position)?
                        .clone();
                    checkpoint.advance_to(position.checked_add(1)?);
                    checkpoint.last_selected?
                };
                *self.position_last.borrow_mut() = Some((position, selected));
                return Some(selected);
            }
        }
        if let Some((last_position, selected)) = self.position_last.borrow().as_ref()
            && *last_position == position
        {
            return Some(*selected);
        }
        let mut replay = self.position_replay.borrow_mut();
        let (mut positions, mut index, mut rng, mut next) = replay.take().unwrap_or_else(|| {
            let mut positions = self.initial_positions.clone();
            let mut rng = self
                .root
                .derive_generator::<ConfiguredRandomGenerator>("dataset.sampler.shuffle");
            rng.shuffle(&mut positions);
            (positions, 0, rng, 0)
        });
        if position < next {
            positions.clone_from(&self.initial_positions);
            rng = self
                .root
                .derive_generator::<ConfiguredRandomGenerator>("dataset.sampler.shuffle");
            rng.shuffle(&mut positions);
            index = 0;
            next = 0;
        }
        while next < position {
            if index == positions.len() {
                rng.shuffle(&mut positions);
                index = 0;
            }
            index += 1;
            next += 1;
        }
        if index == positions.len() {
            rng.shuffle(&mut positions);
            index = 0;
        }
        let selected = positions[index];
        index += 1;
        *replay = Some((positions, index, rng, next.saturating_add(1)));
        drop(replay);
        *self.position_last.borrow_mut() = Some((position, selected));
        Some(selected)
    }

    fn start_full_pass(&mut self, position: Option<u64>) -> Result<()> {
        if let Some(start) = position {
            if self.full_pass_replay.borrow().is_none() {
                // Reconstruct the original epoch only for the first full pass.
                // Later passes continue this replay's rotated RNG stream instead.
                self.at_position(start).ok_or_else(|| {
                    DatasetError::Validation(
                        "position-addressed full pass requires a reproducible shuffle".into(),
                    )
                })?;
                let Some((positions, _, rng, _)) = self.position_replay.borrow().clone() else {
                    return Err(DatasetError::Validation(
                        "full-pass replay did not retain its initial checkpoint".into(),
                    ));
                };
                let index = (start % self.positions.len() as u64) as usize;
                let mut rotated = positions;
                rotated.rotate_left(index);
                self.positions = rotated.clone();
                self.index = 0;
                self.rng = rng.clone();
                let checkpoint = ShuffleFullPassCheckpoint {
                    next: start,
                    positions: rotated,
                    index: 0,
                    rng,
                    last_selected: None,
                };
                self.full_pass_replay = RefCell::new(Some(ShuffleFullPassReplay {
                    checkpoints: vec![checkpoint.clone()],
                    current: checkpoint,
                }));
            } else {
                let mut full_pass = self.full_pass_replay.borrow_mut();
                let Some(replay) = full_pass.as_mut() else {
                    return Err(DatasetError::Validation(
                        "full-pass replay is missing after initialization".into(),
                    ));
                };
                if replay
                    .checkpoints
                    .last()
                    .is_some_and(|last| last.next == start)
                {
                    if replay.current.next != start {
                        let Some(checkpoint) = replay.checkpoints.last().cloned() else {
                            return Err(DatasetError::Validation(
                                "full-pass replay is missing its latest checkpoint".into(),
                            ));
                        };
                        replay.current = checkpoint;
                    }
                } else {
                    let Some(mut checkpoint) = (if start >= replay.current.next {
                        Some(replay.current.clone())
                    } else {
                        replay
                            .checkpoints
                            .iter()
                            .rev()
                            .find(|checkpoint| checkpoint.next <= start)
                            .cloned()
                    }) else {
                        return Err(DatasetError::Validation(
                            "full-pass replay has no checkpoint at or before the requested base"
                                .into(),
                        ));
                    };
                    checkpoint.advance_to(start);
                    let index = checkpoint.index;
                    if index < checkpoint.positions.len() {
                        checkpoint.positions.rotate_left(index);
                        checkpoint.index = 0;
                    }
                    checkpoint.last_selected = None;
                    replay
                        .checkpoints
                        .retain(|checkpoint| checkpoint.next <= start);
                    replay.current = checkpoint.clone();
                    replay.checkpoints.push(checkpoint);
                }
                self.positions = replay.current.positions.clone();
                self.index = replay.current.index;
                self.rng = replay.current.rng.clone();
            }
        } else {
            *self.full_pass_replay.borrow_mut() = None;
            if 0 < self.index && self.index < self.positions.len() {
                self.positions.rotate_left(self.index);
                self.index = 0;
            }
        }
        Ok(())
    }
}

/// Wraps a sampler so this worker group yields only the positions it owns.
///
/// Over a sequential inner sampler the draw position is the instance index, so worker group
/// `k` yields instances `{k, k+N, k+2N, …}`; paired with the autonomous issuer's
/// `global_ordinal = position`, a merged `N`-worker-group run lands each instance at the
/// same ordinal a single worker group would — a byte-identical trace set. (Over a random
/// inner sampler it partitions draw order rather than instance index; a merge stays
/// well-formed but is not one-worker-group-identical.)
pub struct PartitionedSampler {
    inner: Box<dyn Sampler>,
    partition: ModuloWorkerGroupPartition,
    position: u64,
}

impl PartitionedSampler {
    /// Wraps `inner` with `partition`'s ownership filter.
    pub fn new(inner: Box<dyn Sampler>, partition: ModuloWorkerGroupPartition) -> Self {
        Self {
            inner,
            partition,
            position: 0,
        }
    }

    /// Wraps `inner` with this process's worker group partition when it is one worker group of a
    /// multi-worker-group run; otherwise returns `inner` unchanged (single process or the
    /// identity partition), so non-worker-group sampling stays byte-identical.
    pub fn from_env(inner: Box<dyn Sampler>) -> Box<dyn Sampler> {
        Self::for_partition(inner, ModuloWorkerGroupPartition::from_env())
    }

    /// A multi-worker-group partition (`worker_group_count > 1`) applies the ownership filter;
    /// `None` or the identity partition returns `inner` unchanged. Unlike
    /// [`Self::from_env`], this accepts worker-local partitions that process-global
    /// environment variables cannot represent.
    pub fn for_partition(
        inner: Box<dyn Sampler>,
        partition: Option<ModuloWorkerGroupPartition>,
    ) -> Box<dyn Sampler> {
        match partition {
            Some(partition) if partition.worker_group_count() > 1 => {
                Box::new(Self::new(inner, partition))
            }
            _ => inner,
        }
    }
}

impl Sampler for PartitionedSampler {
    fn next(&mut self) -> ResidentPosition {
        loop {
            let owned = self.partition.owns(self.position);
            self.position += 1;
            if owned {
                return self.inner.next();
            }
            // Skip the unowned draw without materializing its resident position.
            self.inner.advance();
        }
    }

    fn start_full_pass(&mut self, position: Option<u64>) -> Result<()> {
        self.inner.start_full_pass(position)
    }
}

/// One sampler instance shared by handle, so several owners step one cursor.
///
/// A run builds one sampler and every phase draws from it, but each phase
/// builds its own conversation source: the instance has to outlive any single
/// source for its draw cursor to survive the phase boundary. Worker-local by
/// construction — [`Sampler`] carries no `Send` bound and every draw happens on
/// the thread that owns the handle. Sharing component state alone does not prove
/// issued-request order across phases.
#[derive(Clone)]
pub struct SharedSampler(Rc<RefCell<Box<dyn Sampler>>>);

impl SharedSampler {
    /// Take ownership of `inner` and hand out cloneable draw handles to it.
    pub fn new(inner: Box<dyn Sampler>) -> Self {
        Self(Rc::new(RefCell::new(inner)))
    }
}

impl Sampler for SharedSampler {
    fn next(&mut self) -> ResidentPosition {
        // Draws are never reentrant: a borrow is taken and released inside one
        // call, and the handle is worker-local.
        self.0.borrow_mut().next()
    }

    fn advance(&mut self) {
        self.0.borrow_mut().advance();
    }

    fn at_position(&self, position: u64) -> Option<ResidentPosition> {
        self.0.borrow().at_position(position)
    }

    fn start_full_pass(&mut self, position: Option<u64>) -> Result<()> {
        self.0.borrow_mut().start_full_pass(position)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::sync::Arc;

    use super::*;
    use crate::dataset::model::{Conversation, ConversationContextMode};
    use crate::dataset::runtime_dataset::{Dataset, ResidentDatasetView};
    use aiperf_core::segment_store::LayeredSegmentBuilder;

    fn test_view_with_positions<const N: usize>(positions: [usize; N]) -> ResidentDatasetView {
        let conversation_count = positions
            .iter()
            .copied()
            .max()
            .map_or(0, |position| position + 1);
        let dataset = Arc::new(
            Dataset::new(
                (0..conversation_count)
                    .map(|position| {
                        let mut conversation = Conversation::new(position.to_string());
                        conversation.turns.push(Default::default());
                        conversation
                    })
                    .collect(),
                Arc::new(LayeredSegmentBuilder::new().freeze().unwrap()),
                Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
                "sequential",
                ConversationContextMode::DeltasWithoutResponses,
            )
            .unwrap(),
        );
        ResidentDatasetView::full(dataset)
            .derive(Arc::from(positions))
            .unwrap()
    }

    #[test]
    fn full_pass_sampling_normalizes_and_whitelists_supported_strategies() {
        for supported in ["sequential", "Sequential", "SHUFFLE", "shuffle"] {
            assert!(supports_full_pass_sampling(supported), "{supported:?}");
        }
        for unsupported in [
            "random",
            " Random ",
            " Sequential ",
            " shuffle ",
            "custom",
            "",
            "sequentialish",
        ] {
            assert!(!supports_full_pass_sampling(unsupported), "{unsupported:?}");
        }
    }

    #[test]
    fn sequential_sampler_returns_selected_resident_positions_in_view_order() {
        let view = test_view_with_positions([7, 2, 9]);
        let mut sampler = SequentialSamplerFactory
            .create(&view, RngRoot::new(Some(1)))
            .unwrap();

        assert_eq!(sampler.next(), 7);
        assert_eq!(sampler.next(), 2);
        assert_eq!(sampler.next(), 9);
        assert_eq!(sampler.next(), 7);
    }

    #[test]
    fn position_addressing_returns_selected_resident_positions_after_wraparound() {
        let view = test_view_with_positions([11, 3, 8, 1]);
        let sampler = SequentialSamplerFactory
            .create(&view, RngRoot::new(Some(1)))
            .unwrap();

        assert_eq!(sampler.at_position(1), Some(3));
        assert_eq!(sampler.at_position(4), Some(11));
    }

    fn positions() -> Vec<ResidentPosition> {
        vec![0, 1, 2, 3]
    }

    #[test]
    fn empty_samplers_are_rejected() {
        assert!(matches!(
            SequentialSampler::new(Vec::new()),
            Err(DatasetError::EmptySampler)
        ));
    }

    #[test]
    fn sequential_wraps_in_authored_order() {
        let mut sampler = SequentialSampler::new(positions()).unwrap();
        let sampled: Vec<_> = (0..6).map(|_| sampler.next()).collect();
        assert_eq!(sampled, vec![0, 1, 2, 3, 0, 1]);
    }

    /// The whole point of `at_position`: it must agree, element for element,
    /// with walking the sampler statefully — including across recycle wraps.
    /// That agreement is what lets W threads each compute their own slice of
    /// one draw sequence with no shared state.
    #[test]
    fn at_position_agrees_with_walking_the_sequential_sampler() {
        let mut walked = SequentialSampler::new(positions()).unwrap();
        let addressed = SequentialSampler::new(positions()).unwrap();
        // `positions()` has 4 entries; 10 draws exercises two full wraps.
        for position in 0..10u64 {
            assert_eq!(
                addressed.at_position(position),
                Some(walked.next()),
                "position {position} must equal the {position}th stateful draw"
            );
        }
    }

    /// Seeded random and shuffle samplers replay their established streams from
    /// the root for each absolute position, so a partitioned run can select the
    /// same global draws as a single worker group.
    #[test]
    fn seeded_random_sampler_position_addressing_matches_its_stateful_stream() {
        let root = RngRoot::new(Some(7));
        let mut walked = RandomSampler::new(positions(), root).unwrap();
        let addressed = RandomSampler::new(positions(), root).unwrap();
        for position in 0..64u64 {
            assert_eq!(
                addressed.at_position(position),
                Some(walked.next()),
                "position {position} must equal the {position}th stateful random draw"
            );
        }
    }

    #[test]
    fn seeded_shuffle_sampler_position_addressing_matches_its_stateful_stream() {
        let root = RngRoot::new(Some(7));
        let mut walked = ShuffleSampler::new(positions(), root).unwrap();
        let addressed = ShuffleSampler::new(positions(), root).unwrap();
        for position in 0..64u64 {
            assert_eq!(
                addressed.at_position(position),
                Some(walked.next()),
                "position {position} must equal the {position}th stateful shuffle draw"
            );
        }
    }

    #[test]
    fn partitioned_sampler_yields_disjoint_owned_resident_positions() {
        let view = test_view_with_positions([11, 3, 8, 1]);
        // Over a sequential inner, worker group 0 owns global draws 0,2 and worker group 1 owns 1,3.
        let mut cell0 = PartitionedSampler::new(
            SequentialSamplerFactory
                .create(&view, RngRoot::new(Some(1)))
                .unwrap(),
            ModuloWorkerGroupPartition::new(0, 2).unwrap(),
        );
        let mut cell1 = PartitionedSampler::new(
            SequentialSamplerFactory
                .create(&view, RngRoot::new(Some(1)))
                .unwrap(),
            ModuloWorkerGroupPartition::new(1, 2).unwrap(),
        );
        assert_eq!([cell0.next(), cell0.next()], [11, 8]);
        assert_eq!([cell1.next(), cell1.next()], [3, 1]);
    }

    #[test]
    fn shuffle_visits_every_id_once_per_cycle_and_reproduces() {
        let mut first = ShuffleSampler::new(positions(), RngRoot::new(Some(42))).unwrap();
        let mut second = ShuffleSampler::new(positions(), RngRoot::new(Some(42))).unwrap();
        let a: Vec<_> = (0..8).map(|_| first.next()).collect();
        let b: Vec<_> = (0..8).map(|_| second.next()).collect();
        assert_eq!(a, b);
        assert_eq!(a[..4].iter().collect::<HashSet<_>>().len(), 4);
        assert_eq!(a[4..].iter().collect::<HashSet<_>>().len(), 4);
    }

    #[test]
    fn random_with_replacement_reproduces() {
        let mut first = RandomSampler::new(positions(), RngRoot::new(Some(7))).unwrap();
        let mut second = RandomSampler::new(positions(), RngRoot::new(Some(7))).unwrap();
        let a: Vec<_> = (0..100).map(|_| first.next()).collect();
        let b: Vec<_> = (0..100).map(|_| second.next()).collect();
        assert_eq!(a, b);
    }

    /// A phase boundary must not restart the draw: the run keeps ONE sampler
    /// instance, so the second phase continues where the first stopped rather
    /// than replaying it. Rebuilding the sampler per phase from the same seed
    /// is exactly the bug this guards.
    #[test]
    fn random_sampler_continues_cursor_across_simulated_phase_boundary() {
        let mut sampler = RandomSampler::new(positions(), RngRoot::new(Some(7))).unwrap();
        let phase_one: Vec<_> = (0..20).map(|_| sampler.next()).collect();
        let phase_two: Vec<_> = (0..20).map(|_| sampler.next()).collect();
        assert_ne!(
            phase_one, phase_two,
            "second phase must continue the cursor, not restart it"
        );
        let mut rebuilt = RandomSampler::new(positions(), RngRoot::new(Some(7))).unwrap();
        let replayed: Vec<_> = (0..20).map(|_| rebuilt.next()).collect();
        assert_eq!(
            phase_one, replayed,
            "a fresh sampler on the same seed replays phase one"
        );
    }

    /// The shared handle is what carries that one instance across the phase
    /// boundary: two handles to it step a single cursor.
    #[test]
    fn shared_sampler_handles_step_one_cursor() {
        let shared = SharedSampler::new(Box::new(SequentialSampler::new(positions()).unwrap()));
        let mut phase_one = shared.clone();
        let mut phase_two = shared;
        assert_eq!([phase_one.next(), phase_one.next()], [0, 1]);
        assert_eq!([phase_two.next(), phase_two.next()], [2, 3]);
    }

    #[test]
    fn shuffle_full_pass_covers_every_position_after_earlier_draws() {
        for prior in [0, 3, 8, 11] {
            let mut sampler = ShuffleSampler::new(positions(), RngRoot::new(Some(42))).unwrap();
            let _: Vec<_> = (0..prior).map(|_| sampler.next()).collect();
            sampler.start_full_pass(None).unwrap();
            let count = sampler.positions.len();
            let pass: Vec<_> = (0..count).map(|_| sampler.next()).collect();
            assert_eq!(
                pass.iter().copied().collect::<HashSet<_>>(),
                (0..count).collect()
            );
        }
    }

    #[test]
    fn shuffle_full_pass_places_warmup_draws_last() {
        let mut sampler = ShuffleSampler::new(positions(), RngRoot::new(Some(42))).unwrap();
        let warmup: Vec<_> = (0..3).map(|_| sampler.next()).collect();
        sampler.start_full_pass(None).unwrap();
        let count = sampler.positions.len();
        let pass: Vec<_> = (0..count).map(|_| sampler.next()).collect();
        assert_eq!(&pass[count - 3..], warmup.as_slice());
    }

    #[test]
    fn position_addressed_full_pass_uses_one_shared_rotation_across_shards() {
        for base in [0, 3, 8, 11] {
            let sampler = ShuffleSampler::new(positions(), RngRoot::new(Some(7))).unwrap();
            let mut left = SharedSampler::new(Box::new(sampler));
            let right = left.clone();
            left.start_full_pass(Some(base)).unwrap();
            let per_shard = positions().len() as u64 / 2;
            let left_draws: Vec<_> = (0..per_shard)
                .map(|offset| left.at_position(base + offset * 2).unwrap())
                .collect();
            let right_draws: Vec<_> = (0..per_shard)
                .map(|offset| right.at_position(base + 1 + offset * 2).unwrap())
                .collect();
            let ordered = (0..positions().len())
                .map(|index| {
                    if index % 2 == 0 {
                        left_draws[index / 2]
                    } else {
                        right_draws[index / 2]
                    }
                })
                .collect::<Vec<_>>();
            let mut reference = ShuffleSampler::new(positions(), RngRoot::new(Some(7))).unwrap();
            for _ in 0..base {
                reference.next();
            }
            reference.start_full_pass(None).unwrap();
            let expected = (0..positions().len())
                .map(|_| reference.next())
                .collect::<Vec<_>>();
            assert_eq!(
                ordered, expected,
                "base {base} must replay the shared rotated pass in global position order"
            );
        }
    }

    #[test]
    fn position_replay_matches_stateful_rng_across_consecutive_full_passes() {
        let mut addressed = ShuffleSampler::new(positions(), RngRoot::new(Some(7))).unwrap();
        let mut stateful = ShuffleSampler::new(positions(), RngRoot::new(Some(7))).unwrap();
        assert_eq!(addressed.at_position(0), Some(stateful.next()));

        addressed.start_full_pass(Some(1)).unwrap();
        stateful.start_full_pass(None).unwrap();
        for position in 1..=5 {
            assert_eq!(
                addressed.at_position(position),
                Some(stateful.next()),
                "first pass and its unused lookahead diverged at {position}"
            );
        }

        addressed.start_full_pass(Some(6)).unwrap();
        stateful.start_full_pass(None).unwrap();
        for position in 6..=10 {
            assert_eq!(
                addressed.at_position(position),
                Some(stateful.next()),
                "second pass and its unused lookahead diverged at {position}"
            );
        }
        let replay = addressed.full_pass_replay.borrow();
        assert_eq!(
            replay.as_ref().map(|replay| replay.checkpoints.len()),
            Some(2),
            "replay retains phase checkpoints, not every absolute draw"
        );
    }

    #[test]
    fn registry_builds_named_strategies_and_rejects_unknown_names() {
        let view = test_view_with_positions([6, 2, 9, 1]);
        let registry = SamplerRegistry::with_builtin_strategies().unwrap();
        assert_eq!(registry.names(), ["random", "sequential", "shuffle"]);
        let mut sequential = registry
            .create("SEQUENTIAL", &view, RngRoot::new(Some(1)))
            .unwrap();
        assert_eq!(sequential.next(), 6);
        let mut shuffle = registry
            .create("shuffle", &view, RngRoot::new(Some(9)))
            .unwrap();
        let cycle = (0..4).map(|_| shuffle.next()).collect::<HashSet<_>>();
        assert_eq!(cycle.len(), 4);
        assert!(
            registry
                .create("missing", &view, RngRoot::new(Some(1)))
                .err()
                .unwrap()
                .to_string()
                .contains("registered strategies")
        );
    }
}
