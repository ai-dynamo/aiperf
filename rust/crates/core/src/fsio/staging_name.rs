// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Collision-checked names for staged files that are renamed or linked into
//! place.
//!
//! A staged file needs a name no concurrent writer shares, but the name carries
//! no meaning: the publication that follows (rename or no-replace link) is what
//! establishes the artifact. The identity here is therefore an authority —
//! `<process id>-<process-wide ordinal>` — rather than random entropy, and
//! uniqueness is **checked** instead of assumed: the caller creates the staged
//! file exclusively under each candidate and a taken name
//! ([`ErrorKind::AlreadyExists`]) advances to the next ordinal. Distinct
//! processes sharing a directory (containers that each see pid 1 on one
//! volume, a recycled pid, or a leftover from a crashed writer) are therefore
//! skipped rather than clobbered, and threads in one process never reuse an
//! ordinal.
//!
//! The ordinal counter starts at the wall-clock nanoseconds when the process
//! first stages a file, not at zero. Some publications deliberately retain
//! their named staging leaves (a retained leaf is never unlinked by name), and
//! containers that each see pid 1 on one volume would otherwise all start at
//! ordinal 0 and walk past every earlier process's leaves until
//! [`MAX_STAGING_ATTEMPTS`] is exhausted and publication fails for good. A
//! time-seeded base puts each process in an ordinal range no earlier process
//! reached, so a repeated run skips nothing. The base is a nonsemantic
//! starting point, not an identity or a secret: exclusive creation stays the
//! sole arbiter, and a backwards clock only costs bounded skips.
//!
//! The helper only chooses names. Opening the candidate create-new, no-follow
//! and owner-only, and cleaning it up on failure, stay with the caller so each
//! site keeps its descriptor-relative or path-based custody.

use std::io::{self, ErrorKind};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// How many candidate names one call tries before reporting exhaustion.
///
/// A taken name is a leftover: a crashed writer's, or a predecessor process's
/// retained leaf on a shared directory. The time-seeded base keeps a fresh
/// process out of its predecessors' range, so exhaustion means the directory is
/// badly polluted rather than busy; surfacing it is better than looping.
pub const MAX_STAGING_ATTEMPTS: u32 = 1024;

static NEXT_ORDINAL: OnceLock<AtomicU64> = OnceLock::new();

/// The first ordinal a process hands out: its wall-clock nanoseconds since the
/// Unix epoch, saturating. A clock before the epoch starts at zero, which is
/// still safe because exclusive creation decides every name.
fn initial_ordinal(since_epoch: Option<Duration>) -> u64 {
    since_epoch.map_or(0, |elapsed| {
        u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX)
    })
}

/// The ordinal a process starts its staging sequence from: wall-clock
/// nanoseconds since the Unix epoch, saturating.
///
/// Shared with every other staged-name site in this module tree so each one
/// lands in an ordinal range no earlier process reached instead of walking past
/// the leaves those processes deliberately retained.
pub(crate) fn process_ordinal_base() -> u64 {
    initial_ordinal(SystemTime::now().duration_since(UNIX_EPOCH).ok())
}

fn process_counter() -> &'static AtomicU64 {
    NEXT_ORDINAL.get_or_init(|| AtomicU64::new(process_ordinal_base()))
}

fn claim_ordinal(next: &AtomicU64) -> io::Result<u64> {
    next.try_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
        value.checked_add(1)
    })
    .map_err(|_| io::Error::other("staging identity counter exhausted"))
}

/// Thread-local ordinal override so a test can make a name collision real
/// instead of hoping the process-wide counter lands on occupied names.
#[cfg(any(test, feature = "test-util"))]
mod forced {
    use std::cell::Cell;
    use std::io;

    thread_local! {
        pub(super) static NEXT: Cell<Option<u64>> = const { Cell::new(None) };
    }

    /// Claim from the forced sequence when this thread has one.
    pub(super) fn claim() -> Option<io::Result<u64>> {
        NEXT.with(|next| {
            let current = next.get()?;
            Some(match current.checked_add(1) {
                Some(following) => {
                    next.set(Some(following));
                    Ok(current)
                }
                None => Err(io::Error::other("staging identity counter exhausted")),
            })
        })
    }
}

/// While alive, [`create_staged`] on this thread hands out ordinals
/// `start, start + 1, …` instead of the process-wide counter, so a test can
/// pre-occupy exactly those names and observe real collisions.
///
/// Other threads are unaffected. Not reentrant: one guard per thread.
#[cfg(any(test, feature = "test-util"))]
#[must_use = "the override ends when the guard is dropped"]
pub struct ForcedOrdinals(());

/// Force this thread's staging ordinals to start at `start`.
///
/// # Panics
///
/// When this thread already holds a [`ForcedOrdinals`] guard.
#[cfg(any(test, feature = "test-util"))]
pub fn force_ordinals_from(start: u64) -> ForcedOrdinals {
    forced::NEXT.with(|next| {
        assert!(next.get().is_none(), "ordinals are already forced");
        next.set(Some(start));
    });
    ForcedOrdinals(())
}

#[cfg(any(test, feature = "test-util"))]
impl ForcedOrdinals {
    /// The next ordinal this thread would claim; after a call it equals
    /// `start` plus the number of candidates tried.
    #[must_use]
    pub fn next_ordinal(&self) -> u64 {
        forced::NEXT.with(|next| next.get().unwrap_or(u64::MAX))
    }
}

#[cfg(any(test, feature = "test-util"))]
impl Drop for ForcedOrdinals {
    fn drop(&mut self) {
        forced::NEXT.with(|next| next.set(None));
    }
}

/// Build the staged-file name for one candidate: `.<stem>.<pid>-<ordinal>.tmp`.
///
/// `stem` is the leaf the file will be published as (or another short label);
/// it must be a single path component, which the caller already holds.
#[must_use]
pub fn staging_name(stem: &str, process_id: u32, ordinal: u64) -> String {
    format!(".{stem}.{process_id}-{ordinal}.tmp")
}

/// Whether `candidate` is a name [`staging_name`] produced for `stem`.
///
/// Lets tests and scratch-namespace reservations recognise their own staged
/// names without hard-coding the identity layout.
#[must_use]
pub fn is_staging_name(candidate: &str, stem: &str) -> bool {
    let Some(identity) = candidate
        .strip_prefix('.')
        .and_then(|rest| rest.strip_prefix(stem))
        .and_then(|rest| rest.strip_prefix('.'))
        .and_then(|rest| rest.strip_suffix(".tmp"))
    else {
        return false;
    };
    let Some((process_id, ordinal)) = identity.split_once('-') else {
        return false;
    };
    process_id.parse::<u32>().is_ok() && ordinal.parse::<u64>().is_ok()
}

/// Create a staged file under the first free candidate name for `stem`.
///
/// `create` must create the file exclusively (`O_EXCL`/`create_new`) and return
/// [`ErrorKind::AlreadyExists`] when the name is taken; any other error is
/// returned unchanged without further attempts. On success the winning name and
/// whatever `create` produced are returned.
///
/// # Errors
///
/// The first non-collision error from `create`; [`ErrorKind::AlreadyExists`]
/// after [`MAX_STAGING_ATTEMPTS`] consecutive collisions; or an error when the
/// process-wide ordinal counter is exhausted.
pub fn create_staged<T>(
    stem: &str,
    create: impl FnMut(&str) -> io::Result<T>,
) -> io::Result<(String, T)> {
    create_staged_with(
        || {
            #[cfg(any(test, feature = "test-util"))]
            if let Some(forced) = forced::claim() {
                return forced;
            }
            claim_ordinal(process_counter())
        },
        std::process::id(),
        stem,
        create,
    )
}

#[cfg(test)]
fn create_staged_from<T>(
    next: &AtomicU64,
    process_id: u32,
    stem: &str,
    create: impl FnMut(&str) -> io::Result<T>,
) -> io::Result<(String, T)> {
    create_staged_with(|| claim_ordinal(next), process_id, stem, create)
}

fn create_staged_with<T>(
    mut claim: impl FnMut() -> io::Result<u64>,
    process_id: u32,
    stem: &str,
    mut create: impl FnMut(&str) -> io::Result<T>,
) -> io::Result<(String, T)> {
    for _ in 0..MAX_STAGING_ATTEMPTS {
        let ordinal = claim()?;
        let name = staging_name(stem, process_id, ordinal);
        match create(&name) {
            Ok(created) => return Ok((name, created)),
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error),
        }
    }
    Err(io::Error::new(
        ErrorKind::AlreadyExists,
        format!("no free staging name for {stem} after {MAX_STAGING_ATTEMPTS} attempts"),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::fs::OpenOptions;
    use std::sync::{Arc, Barrier, Mutex};

    fn create_new(directory: &std::path::Path) -> impl FnMut(&str) -> io::Result<std::fs::File> {
        let directory = directory.to_path_buf();
        move |name| {
            OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(directory.join(name))
        }
    }

    #[test]
    fn name_round_trips_through_the_recogniser() {
        let name = staging_name(".aiperf_results_ready.json", 7, 42);
        assert_eq!(name, "..aiperf_results_ready.json.7-42.tmp");
        assert!(is_staging_name(&name, ".aiperf_results_ready.json"));
        for foreign in [
            ".latest.txt.tmp",
            ".latest.txt.7.tmp",
            ".latest.txt.x-1.tmp",
            ".latest.txt.1-y.tmp",
            "latest.txt.1-2.tmp",
            ".other.1-2.tmp",
            ".latest.txt.1-2.tmp.json",
        ] {
            assert!(!is_staging_name(foreign, "latest.txt"), "{foreign}");
        }
    }

    #[test]
    fn taken_names_are_skipped_not_clobbered() {
        let directory = tempfile::tempdir().unwrap();
        let counter = AtomicU64::new(0);
        // Another writer (same pid, e.g. a second container on one volume)
        // already holds the first three candidates.
        for ordinal in 0..3 {
            std::fs::write(
                directory.path().join(staging_name("latest", 9, ordinal)),
                b"foreign",
            )
            .unwrap();
        }
        let (name, _file) =
            create_staged_from(&counter, 9, "latest", create_new(directory.path())).unwrap();
        assert_eq!(name, staging_name("latest", 9, 3));
        for ordinal in 0..3 {
            assert_eq!(
                std::fs::read(directory.path().join(staging_name("latest", 9, ordinal))).unwrap(),
                b"foreign"
            );
        }
    }

    #[test]
    fn a_later_process_base_skips_the_retained_leaves_of_earlier_processes() {
        // An earlier pid-1 process retained more leaves than one call may skip.
        // A counter that restarts at zero never gets past them; a time-seeded
        // base lands beyond them on the first attempt.
        let directory = tempfile::tempdir().unwrap();
        let old_base = initial_ordinal(Some(Duration::from_secs(1)));
        let retained = 2 * u64::from(MAX_STAGING_ATTEMPTS);
        for ordinal in old_base..old_base + retained {
            std::fs::write(
                directory.path().join(staging_name("marker", 1, ordinal)),
                b"retained",
            )
            .unwrap();
        }

        let restarted = AtomicU64::new(old_base);
        let exhausted =
            create_staged_from(&restarted, 1, "marker", create_new(directory.path())).unwrap_err();
        assert_eq!(exhausted.kind(), ErrorKind::AlreadyExists);

        let later = AtomicU64::new(initial_ordinal(Some(Duration::from_secs(2))));
        let mut attempts = 0_u32;
        let mut create = create_new(directory.path());
        create_staged_from(&later, 1, "marker", |name| {
            attempts += 1;
            create(name)
        })
        .unwrap();
        assert_eq!(attempts, 1);
    }

    #[test]
    fn the_process_counter_is_seeded_from_wall_clock_nanoseconds() {
        assert_eq!(initial_ordinal(None), 0);
        assert_eq!(
            initial_ordinal(Some(Duration::from_nanos(123_456_789))),
            123_456_789
        );
        assert_eq!(initial_ordinal(Some(Duration::MAX)), u64::MAX);
        // Seconds-since-epoch scale in nanoseconds: far from a zero start.
        assert!(claim_ordinal(process_counter()).unwrap() > 1_000_000_000_000_000_000);
    }

    #[test]
    fn forced_ordinals_make_collisions_real_and_end_with_the_guard() {
        let directory = tempfile::tempdir().unwrap();
        for ordinal in 10..13 {
            std::fs::write(
                directory
                    .path()
                    .join(staging_name("marker", std::process::id(), ordinal)),
                b"foreign",
            )
            .unwrap();
        }
        let forced = force_ordinals_from(10);
        let (name, _file) = create_staged("marker", create_new(directory.path())).unwrap();
        assert_eq!(name, staging_name("marker", std::process::id(), 13));
        assert_eq!(forced.next_ordinal(), 14);
        drop(forced);
        // Back on the process-wide counter.
        let (name, _file) = create_staged("marker", create_new(directory.path())).unwrap();
        assert_ne!(name, staging_name("marker", std::process::id(), 14));
    }

    #[test]
    fn exhaustion_is_reported_after_a_bounded_number_of_attempts() {
        let counter = AtomicU64::new(0);
        let mut attempts = 0_u32;
        let error = create_staged_from(&counter, 1, "latest", |_| {
            attempts += 1;
            Err::<(), _>(io::Error::from(ErrorKind::AlreadyExists))
        })
        .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::AlreadyExists);
        assert_eq!(attempts, MAX_STAGING_ATTEMPTS);
    }

    #[test]
    fn other_errors_stop_immediately() {
        let counter = AtomicU64::new(0);
        let mut attempts = 0_u32;
        let error = create_staged_from(&counter, 1, "latest", |_| {
            attempts += 1;
            Err::<(), _>(io::Error::from(ErrorKind::PermissionDenied))
        })
        .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::PermissionDenied);
        assert_eq!(attempts, 1);
    }

    #[test]
    fn counter_exhaustion_is_an_error_not_a_wrap() {
        let counter = AtomicU64::new(u64::MAX);
        let error = create_staged_from(&counter, 1, "latest", |_| Ok(())).unwrap_err();
        assert!(error.to_string().contains("counter exhausted"));
        assert_eq!(counter.load(Ordering::Relaxed), u64::MAX);
    }

    #[test]
    fn concurrent_creators_never_share_a_name() {
        const THREADS: usize = 8;
        const PER_THREAD: usize = 64;
        let directory = tempfile::tempdir().unwrap();
        let barrier = Arc::new(Barrier::new(THREADS));
        let names = Arc::new(Mutex::new(HashSet::new()));
        std::thread::scope(|scope| {
            for _ in 0..THREADS {
                let barrier = Arc::clone(&barrier);
                let names = Arc::clone(&names);
                let path = directory.path();
                scope.spawn(move || {
                    barrier.wait();
                    for _ in 0..PER_THREAD {
                        let (name, _file) = create_staged("marker", create_new(path)).unwrap();
                        assert!(names.lock().unwrap().insert(name));
                    }
                });
            }
        });
        assert_eq!(names.lock().unwrap().len(), THREADS * PER_THREAD);
        assert_eq!(
            std::fs::read_dir(directory.path()).unwrap().count(),
            THREADS * PER_THREAD
        );
    }
}
