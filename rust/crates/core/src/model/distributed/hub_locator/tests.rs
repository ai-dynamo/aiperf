// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

fn scope(job: &str) -> SlurmRunScope {
    SlurmRunScope::new(job, "3", "run-87e784fc-unique").unwrap()
}

fn freshness() -> RecordFreshness {
    RecordFreshness {
        not_before_unix_ms: 100,
        now_unix_ms: 200,
    }
}

#[test]
fn reserved_ports_select_first_rank_not_smallest_port() {
    for (raw, expected) in [
        ("45000", 45000),
        ("45001,45000", 45001),
        ("45000-45003", 45000),
        ("45000-45003,46000,47000-47002", 45000),
        ("65535", 65535),
        (" 45000,45001 ", 45000),
        ("1-65535", 1),
    ] {
        assert_eq!(reserved_controller_port(raw).unwrap(), expected, "{raw}");
    }
}

#[test]
fn unknown_or_malformed_reservations_never_fall_back() {
    for raw in [
        "",
        " ",
        "(null)",
        "[45000]",
        "45000:45002",
        "45000;45001",
        "0",
        "65536",
        "-1",
        "+45000",
        "45001-45000",
        "45000,",
        ",45000",
        "45000,,45001",
        "45000, 45001",
        "45000,0",
        "45000-45002,45002",
        "45000,45000",
        "45000-45001-45002",
        "45000,not-a-port",
    ] {
        assert!(reserved_controller_port(raw).is_err(), "accepted {raw:?}");
    }
}

#[test]
fn explicit_override_precedes_reservation_but_is_never_defaulted() {
    let topology = SlurmTopology::new(0, 2, "rank-zero").unwrap();
    let plan = SlurmHubPlan::new(
        &topology,
        Some("42000"),
        Some("malformed"),
        Path::new("/job"),
        scope("18"),
    )
    .unwrap();
    assert_eq!(plan, SlurmHubPlan::Bind(HubBinding::Port(42000)));
    let worker = SlurmTopology::new(1, 2, "rank-zero").unwrap();
    assert_eq!(
        SlurmHubPlan::new(
            &worker,
            Some("42000"),
            Some("malformed"),
            Path::new("/job"),
            scope("18"),
        )
        .unwrap(),
        SlurmHubPlan::Locate(HubLocator::Explicit("tcp://rank-zero:42000".to_owned()))
    );
    for raw in ["", "0", "65536", "garbage"] {
        assert!(
            SlurmHubPlan::new(
                &topology,
                Some(raw),
                Some("42000"),
                Path::new("/job"),
                scope("18")
            )
            .is_err()
        );
    }
    assert!(SlurmHubPlan::new(&topology, None, Some(""), Path::new("/job"), scope("18")).is_err());
    let reserved = SlurmHubPlan::new(
        &topology,
        None,
        Some("43000-43001"),
        Path::new("/job"),
        scope("18"),
    )
    .unwrap();
    assert_eq!(reserved, SlurmHubPlan::Bind(HubBinding::Port(43000)));
    assert_eq!(
        SlurmHubPlan::new(
            &worker,
            None,
            Some("43000-43001"),
            Path::new("/job"),
            scope("18"),
        )
        .unwrap(),
        SlurmHubPlan::Locate(HubLocator::Explicit("tcp://rank-zero:43000".to_owned()))
    );
}

/// `AIPERF_CONTROLLER_PORT` is an environment value, so the SLURM path trims
/// surrounding ASCII whitespace before applying the shared grammar. The
/// Kubernetes read of the same variable must normalize identically
/// (`controller_port`), or one value starts a SLURM run and fails a Kubernetes
/// one; this test pins the SLURM half of that contract.
#[test]
fn explicit_port_trims_surrounding_whitespace() {
    let controller = SlurmTopology::new(0, 2, "rank-zero").unwrap();
    let worker = SlurmTopology::new(1, 2, "rank-zero").unwrap();
    for padded in [" 42000", "42000 ", "\t42000\n", " 42000\r\n"] {
        assert_eq!(
            SlurmHubPlan::new(
                &controller,
                Some(padded),
                None,
                Path::new("/job"),
                scope("18")
            )
            .unwrap(),
            SlurmHubPlan::Bind(HubBinding::Port(42000)),
            "{padded:?}"
        );
        assert_eq!(
            SlurmHubPlan::new(&worker, Some(padded), None, Path::new("/job"), scope("18")).unwrap(),
            SlurmHubPlan::Locate(HubLocator::Explicit("tcp://rank-zero:42000".to_owned())),
            "{padded:?}"
        );
    }
    // Trimming whitespace does not make a malformed value acceptable.
    for refused in [" 4 2000", "42000 42001", " ", "0", "65536"] {
        assert!(
            SlurmHubPlan::new(
                &controller,
                Some(refused),
                None,
                Path::new("/job"),
                scope("18")
            )
            .is_err(),
            "accepted {refused:?}"
        );
    }
}

#[test]
fn same_node_distinct_jobs_have_no_invented_port_or_file_collision() {
    let controller = SlurmTopology::new(0, 3, "same-host").unwrap();
    let mut paths = Vec::new();
    for job in ["18", "19"] {
        let SlurmHubPlan::Bind(HubBinding::Ephemeral(file)) =
            SlurmHubPlan::new(&controller, None, None, Path::new("/shared"), scope(job)).unwrap()
        else {
            panic!("only controller must bind zero");
        };
        paths.push(file.path());
        for rank in [1, 2] {
            let worker = SlurmTopology::new(rank, 3, "same-host").unwrap();
            let plan =
                SlurmHubPlan::new(&worker, None, None, Path::new("/shared"), scope(job)).unwrap();
            assert_eq!(
                plan,
                SlurmHubPlan::Locate(HubLocator::EndpointFile(file.clone()))
            );
        }
    }
    assert_ne!(paths[0], paths[1]);
    assert_ne!(
        scope("18").file_name(),
        SlurmRunScope::new("18", "4", "run-87e784fc-unique")
            .unwrap()
            .file_name()
    );
    assert_ne!(
        scope("18").file_name(),
        SlurmRunScope::new("18", "3", "next-run")
            .unwrap()
            .file_name()
    );
}

#[test]
fn identity_framing_is_safe_bounded_and_unambiguous() {
    for bad in ["", ".", "..", "a/b", "a\\b", "x\ny", "x y", "token=secret"] {
        assert!(SlurmRunScope::new(bad, "1", "run").is_err());
    }
    assert!(SlurmRunScope::new(&"x".repeat(65), "1", "run").is_err());
    let maximal = SlurmRunScope::new(&"x".repeat(64), &"s".repeat(64), &"r".repeat(64)).unwrap();
    assert!(maximal.file_name().len() <= 255);
    assert_ne!(
        SlurmRunScope::new("a-s1", "b", "r").unwrap().file_name(),
        SlurmRunScope::new("a", "s1-b", "r").unwrap().file_name()
    );
}

#[test]
fn explicit_local_and_kubernetes_coordinates_stay_unchanged() {
    for coordinate in [
        "tcp://127.0.0.1:9500",
        "tcp://controller.ns.svc.cluster.local:9500",
        "tcp://[::1]:9500",
        "uds:///tmp/hub.sock",
    ] {
        let locator = HubLocator::explicit(coordinate).unwrap();
        assert_eq!(
            locator.read_once(freshness()).unwrap(),
            Some(coordinate.to_owned())
        );
    }
    for bad in [
        "tcp://user:secret@host:9500",
        "tcp://host:9500?token=secret",
        "tcp://host:0",
        "tcp://::1:9500",
        "tcp://host:9500\n",
        "uds://",
        "http://host:9500",
    ] {
        assert!(HubLocator::explicit(bad).is_err(), "accepted {bad:?}");
    }
}

#[test]
fn record_roundtrip_and_public_field_allowlist() {
    let record = PublicHubRecord::new(scope("18"), "rank-zero", 43000, 150).unwrap();
    let bytes = record.encode();
    assert_eq!(
        bytes,
        b"AIPERF_HUB_LOCATOR_V1\n18\n3\nrun-87e784fc-unique\nrank-zero\n43000\n150\n"
    );
    assert_eq!(
        PublicHubRecord::decode(&bytes, &scope("18"), "rank-zero", freshness()).unwrap(),
        record
    );
    assert_eq!(record.coordinate(), "tcp://rank-zero:43000");
    let ipv6 = PublicHubRecord::new(scope("18"), "::1", 43000, 150).unwrap();
    assert_eq!(ipv6.coordinate(), "tcp://[::1]:43000");
    let mut unknown = bytes.clone();
    unknown.extend_from_slice(b"token=must-not-appear\n");
    assert!(PublicHubRecord::decode(&unknown, &scope("18"), "rank-zero", freshness()).is_err());
}

#[test]
fn records_are_fenced_by_job_step_run_and_host() {
    let bytes = PublicHubRecord::new(scope("18"), "rank-zero", 43000, 150)
        .unwrap()
        .encode();
    for expected in [
        scope("19"),
        SlurmRunScope::new("18", "4", "run-87e784fc-unique").unwrap(),
        SlurmRunScope::new("18", "3", "next-run").unwrap(),
    ] {
        assert!(matches!(
            PublicHubRecord::decode(&bytes, &expected, "rank-zero", freshness()),
            Err(HubLocatorError::WrongScope)
        ));
    }
    assert!(matches!(
        PublicHubRecord::decode(&bytes, &scope("18"), "other-host", freshness()),
        Err(HubLocatorError::WrongScope)
    ));
}

#[test]
fn stale_future_truncated_oversized_and_invalid_records_fail_closed() {
    // Lower bound: a publication older than the launch by more than the skew
    // bound is refused as implausible for this launch. (A lag within the bound is
    // launcher/controller clock skew and is accepted — see
    // `controller_clock_lagging_launcher_within_skew_is_accepted`.)
    let launch = 1_000_000;
    for time in [launch - MAX_CLOCK_SKEW_MS - 1, 0] {
        let bytes = PublicHubRecord::new(scope("18"), "rank-zero", 43000, time)
            .unwrap()
            .encode();
        assert!(matches!(
            PublicHubRecord::decode(
                &bytes,
                &scope("18"),
                "rank-zero",
                RecordFreshness {
                    not_before_unix_ms: launch,
                    now_unix_ms: launch,
                },
            ),
            Err(HubLocatorError::Stale)
        ));
    }
    // Upper bound: future-dated beyond the skew bound.
    for time in [200 + MAX_CLOCK_SKEW_MS + 1, u64::MAX] {
        let bytes = PublicHubRecord::new(scope("18"), "rank-zero", 43000, time)
            .unwrap()
            .encode();
        assert!(matches!(
            PublicHubRecord::decode(&bytes, &scope("18"), "rank-zero", freshness()),
            Err(HubLocatorError::Stale)
        ));
    }
    let bytes = PublicHubRecord::new(scope("18"), "rank-zero", 43000, 150)
        .unwrap()
        .encode();
    for bad in [
        bytes[..bytes.len() - 1].to_vec(),
        vec![b'x'; MAX_RECORD_BYTES + 1],
        vec![0xff],
        b"AIPERF_HUB_LOCATOR_V2\n".to_vec(),
    ] {
        assert!(PublicHubRecord::decode(&bad, &scope("18"), "rank-zero", freshness()).is_err());
    }
    assert!(PublicHubRecord::new(scope("18"), "host", 0, 150).is_err());
    assert!(PublicHubRecord::new(scope("18"), "host\nsecret", 45000, 150).is_err());
}

fn decode_at(
    published: u64,
    not_before: u64,
    now: u64,
) -> Result<PublicHubRecord, HubLocatorError> {
    let bytes = PublicHubRecord::new(scope("18"), "rank-zero", 43000, published)
        .unwrap()
        .encode();
    PublicHubRecord::decode(
        &bytes,
        &scope("18"),
        "rank-zero",
        RecordFreshness {
            not_before_unix_ms: not_before,
            now_unix_ms: now,
        },
    )
}

/// Controller clock leads the worker's: a freshly published record looks
/// future-dated by realistic NTP skew (hundreds of ms to seconds). That leg is
/// transient and self-heals once the worker's clock reaches the publication.
#[test]
fn controller_clock_leading_worker_is_transient_and_self_heals() {
    let launch = 1_700_000_000_000;
    for lead in [1, 250, 900, 2_500, 10_000, MAX_CLOCK_SKEW_MS] {
        let published = launch + 50 + lead;
        let worker_now = launch + 50;
        let error = decode_at(published, launch, worker_now).unwrap_err();
        assert!(matches!(error, HubLocatorError::ClockBehind), "lead {lead}");
        assert!(error.is_transient(), "lead {lead}");
        // The same unchanged bytes are accepted once the worker's clock catches up.
        let record = decode_at(published, launch, published).unwrap();
        assert_eq!(record.coordinate(), "tcp://rank-zero:43000");
        assert!(decode_at(published, launch, published + 1).is_ok());
    }
}

/// Launcher clock leads the worker's, so even `not_before` is still in the
/// worker's future. Equally transient within the skew bound.
#[test]
fn launcher_clock_leading_worker_is_transient() {
    let error = decode_at(5_000, 4_800, 3_000).unwrap_err();
    assert!(matches!(error, HubLocatorError::ClockBehind));
    assert!(error.is_transient());
    assert!(decode_at(5_000, 4_800, 5_000).is_ok());
}

/// A record published before this launch by more than the skew bound never
/// becomes fresh (endpoint files are never replaced), whatever the reader's
/// clock reads. A lead beyond the skew bound is refused immediately rather than
/// waited out.
#[test]
fn genuinely_stale_and_far_future_records_are_terminal() {
    let launch = 1_000_000;
    let stale = launch - MAX_CLOCK_SKEW_MS - 1;
    for now in [0, 99, 100, 150, 200, launch, u64::MAX] {
        let error = decode_at(stale, launch, now).unwrap_err();
        assert!(matches!(error, HubLocatorError::Stale), "now {now}");
        assert!(!error.is_transient(), "now {now}");
    }
    let error = decode_at(200 + MAX_CLOCK_SKEW_MS + 1, 100, 200).unwrap_err();
    assert!(matches!(error, HubLocatorError::Stale));
    assert!(!error.is_transient());
    assert!(!HubLocatorError::WrongScope.is_transient());
    assert!(!HubLocatorError::Invalid("port").is_transient());
}

/// The freshness lower bound compares the LAUNCHER's clock (`not_before`)
/// against the CONTROLLER's (`published`), so cross-host skew applies here in
/// the direction the future-dated leg does not cover. A launcher clock ahead of
/// the controller's by realistic NTP skew makes a correctly published record
/// look like it predates the launch; refusing it fails the run permanently,
/// because the endpoint file is never replaced and nothing can self-heal it.
/// The same bound the future-dated leg uses must absorb it.
#[test]
fn controller_clock_lagging_launcher_within_skew_is_accepted() {
    let launch = 1_700_000_000_000;
    for lag in [1, 250, 900, 2_500, 10_000, MAX_CLOCK_SKEW_MS] {
        let published = launch - lag;
        let record = decode_at(published, launch, launch).unwrap();
        assert_eq!(record.coordinate(), "tcp://rank-zero:43000", "lag {lag}");
    }
    // Beyond the bound the lag is not plausible launcher/controller skew and is
    // refused (a different run is already rejected by the scope fence).
    let error = decode_at(launch - MAX_CLOCK_SKEW_MS - 1, launch, launch).unwrap_err();
    assert!(matches!(error, HubLocatorError::Stale));
    assert!(!error.is_transient());
}

#[cfg(target_os = "linux")]
mod filesystem {
    use super::*;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::{DirBuilderExt, PermissionsExt, symlink};
    use std::sync::atomic::{AtomicU64, Ordering};

    struct Directory(PathBuf);
    impl Directory {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            for _ in 0..128 {
                let path = std::env::temp_dir().join(format!(
                    "aiperf-locator-{}-{}",
                    std::process::id(),
                    NEXT.fetch_add(1, Ordering::Relaxed)
                ));
                match std::fs::DirBuilder::new().mode(0o700).create(&path) {
                    Ok(()) => return Self(path),
                    Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                    Err(error) => panic!("temporary directory: {error}"),
                }
            }
            panic!("temporary directory namespace exhausted");
        }
        fn locator(&self) -> EndpointFile {
            EndpointFile::new(&self.0, scope("18"), "rank-zero").unwrap()
        }
    }
    impl Drop for Directory {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn missing_then_complete_publication_and_no_replacement() {
        let dir = Directory::new();
        let locator = dir.locator();
        assert_eq!(locator.read_once(freshness()).unwrap(), None);
        locator.publish(43000, 150).unwrap();
        assert_eq!(
            locator.read_once(freshness()).unwrap(),
            Some("tcp://rank-zero:43000".into())
        );
        assert!(locator.publish(44000, 150).is_err());
        assert_eq!(
            locator.read_once(freshness()).unwrap(),
            Some("tcp://rank-zero:43000".into())
        );
        assert_eq!(
            std::fs::read_dir(&dir.0).unwrap().count(),
            1,
            "temporary files cleaned"
        );
    }

    #[test]
    fn two_same_host_jobs_publish_and_resolve_independently() {
        let dir = Directory::new();
        let mut paths = Vec::new();
        for (job, actual_bound_port) in [("18", 43000), ("19", 44000)] {
            let controller = SlurmTopology::new(0, 2, "same-host").unwrap();
            let worker = SlurmTopology::new(1, 2, "same-host").unwrap();
            let SlurmHubPlan::Bind(HubBinding::Ephemeral(file)) =
                SlurmHubPlan::new(&controller, None, None, &dir.0, scope(job)).unwrap()
            else {
                panic!("controller must request an ephemeral bind");
            };
            let SlurmHubPlan::Locate(locator) =
                SlurmHubPlan::new(&worker, None, None, &dir.0, scope(job)).unwrap()
            else {
                panic!("worker must only locate");
            };
            assert_eq!(locator.read_once(freshness()).unwrap(), None);
            // Deterministically inject the ports returned by the controller's bind.
            file.publish(actual_bound_port, 150).unwrap();
            paths.push((locator, actual_bound_port));
        }
        for (locator, port) in paths {
            assert_eq!(
                locator.read_once(freshness()).unwrap(),
                Some(format!("tcp://same-host:{port}"))
            );
        }
        assert_eq!(std::fs::read_dir(&dir.0).unwrap().count(), 2);
    }

    #[test]
    fn symlink_record_and_ancestor_are_refused() {
        let dir = Directory::new();
        let locator = dir.locator();
        let target = dir.0.join("target");
        std::fs::write(&target, b"do-not-touch").unwrap();
        symlink(&target, locator.path()).unwrap();
        assert!(locator.read_once(freshness()).is_err());
        assert!(locator.publish(43000, 150).is_err());
        assert_eq!(std::fs::read(&target).unwrap(), b"do-not-touch");
        let alias = dir.0.join("alias");
        symlink(&dir.0, &alias).unwrap();
        let nested = EndpointFile::new(&alias, scope("18"), "rank-zero").unwrap();
        assert!(nested.read_once(freshness()).is_err());
        assert!(nested.publish(43000, 150).is_err());
    }

    #[test]
    fn fifo_directory_oversize_and_writable_file_are_refused() {
        let dir = Directory::new();
        let locator = dir.locator();
        let fifo = std::ffi::CString::new(locator.path().as_os_str().as_bytes()).unwrap();
        // SAFETY: valid NUL-terminated temporary pathname; creates no descriptor.
        assert_eq!(unsafe { libc::mkfifo(fifo.as_ptr(), 0o600) }, 0);
        assert!(locator.read_once(freshness()).is_err());
        assert!(locator.publish(43000, 150).is_err());
        std::fs::remove_file(locator.path()).unwrap();
        std::fs::create_dir(locator.path()).unwrap();
        assert!(locator.read_once(freshness()).is_err());
        assert!(locator.publish(43000, 150).is_err());
        std::fs::remove_dir(locator.path()).unwrap();
        std::fs::write(locator.path(), vec![b'x'; MAX_RECORD_BYTES + 1]).unwrap();
        assert!(locator.read_once(freshness()).is_err());
        std::fs::remove_file(locator.path()).unwrap();
        locator.publish(43000, 150).unwrap();
        std::fs::set_permissions(locator.path(), std::fs::Permissions::from_mode(0o666)).unwrap();
        assert!(locator.read_once(freshness()).is_err());
    }

    #[test]
    fn unsafe_directory_and_parent_traversal_are_refused() {
        let dir = Directory::new();
        let locator = dir.locator();
        std::fs::set_permissions(&dir.0, std::fs::Permissions::from_mode(0o777)).unwrap();
        assert!(locator.read_once(freshness()).is_err());
        assert!(locator.publish(43000, 150).is_err());
        assert!(EndpointFile::new(Path::new("relative"), scope("18"), "rank-zero").is_err());
        assert!(EndpointFile::new(Path::new("/tmp/../tmp"), scope("18"), "rank-zero").is_err());
    }

    #[test]
    fn stale_and_wrong_job_records_are_not_treated_as_pending() {
        let dir = Directory::new();
        let locator = dir.locator();
        // A publication older than the launch by more than the skew bound is not
        // plausible launcher/controller skew, so it is refused rather than polled.
        locator.publish(43000, 0).unwrap();
        assert!(matches!(
            locator.read_once(RecordFreshness {
                not_before_unix_ms: MAX_CLOCK_SKEW_MS + 1,
                now_unix_ms: MAX_CLOCK_SKEW_MS + 1,
            }),
            Err(HubLocatorError::Stale)
        ));
        std::fs::remove_file(locator.path()).unwrap();
        // Controller clock leading the worker: transient on the real file path,
        // then resolved from the same unreplaced file once the clock catches up.
        locator.publish(43000, 1_200).unwrap();
        assert!(matches!(
            locator.read_once(freshness()),
            Err(HubLocatorError::ClockBehind)
        ));
        assert_eq!(
            locator
                .read_once(RecordFreshness {
                    not_before_unix_ms: 100,
                    now_unix_ms: 1_200,
                })
                .unwrap(),
            Some("tcp://rank-zero:43000".into())
        );
        std::fs::remove_file(locator.path()).unwrap();
        let other = PublicHubRecord::new(scope("19"), "rank-zero", 43000, 150).unwrap();
        std::fs::write(locator.path(), other.encode()).unwrap();
        assert!(matches!(
            locator.read_once(freshness()),
            Err(HubLocatorError::WrongScope)
        ));
        assert!(locator.publish(44000, 150).is_err());
        assert_eq!(std::fs::read(locator.path()).unwrap(), other.encode());
        assert_eq!(std::fs::read_dir(&dir.0).unwrap().count(), 1);
    }

    #[test]
    fn concurrent_publishers_have_exactly_one_complete_winner() {
        let dir = Directory::new();
        let locator = dir.locator();
        let barrier = std::sync::Barrier::new(2);
        let outcomes = std::thread::scope(|threads| {
            let outcomes: Vec<_> = [43000, 44000]
                .map(|port| {
                    let locator = &locator;
                    let barrier = &barrier;
                    threads.spawn(move || {
                        barrier.wait();
                        locator.publish(port, 150).is_ok()
                    })
                })
                .into_iter()
                .collect();
            outcomes
                .into_iter()
                .map(|thread| thread.join().unwrap())
                .collect::<Vec<_>>()
        });
        assert_eq!(outcomes.iter().filter(|&&won| won).count(), 1);
        let coordinate = locator.read_once(freshness()).unwrap().unwrap();
        assert!(coordinate == "tcp://rank-zero:43000" || coordinate == "tcp://rank-zero:44000");
        assert_eq!(std::fs::read_dir(&dir.0).unwrap().count(), 1);
    }
}
