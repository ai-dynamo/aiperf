// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Host-contention evidence for wall-clock test and bench gates.
//!
//! A wall-clock percentile or skew bound is meaningful only on a quiet host.
//! A shared CI pod's contaminant class is foreign build fleets;
//! scheduler round-trip probes (yield gaps, runqueue waits) were measured
//! blind to it on the 144-core pod (sub-microsecond yield medians while a
//! 200 µs gate's p99 blew out under loadavg 0.78×cores), so the probe names
//! the class directly: a /proc census of cargo/rustc processes plus the
//! machine-wide load average and instantaneous runnable count against the
//! host CPU count. The instantaneous count catches a fresh load ramp while
//! the one-minute mean still reports the preceding quiet interval.

/// Trip fraction shared by host-wide mean and instantaneous runnable count.
/// Mean calibration: quiet <=0.15, loaded 0.78. Startup calibration: runnable
/// 6 before/after drain versus 100–130 under load on 144 CPUs. The latter
/// covered 1.37 seconds, shorter than the kernel's load-average refresh.
const LOAD_TRIP_FRACTION: f64 = 0.5;

/// Host evidence consulted before a wall-clock bound is enforced. Every
/// optional field is `None` when unreadable. Missing evidence cannot establish
/// contention or quiet acceptance: tests keep enforcement; benchmarks report
/// contaminated-unknown non-acceptance.
#[derive(Clone, Copy, Debug)]
pub struct HostContention {
    /// Machine-wide 1-minute load average, when /proc is readable.
    pub load_avg1: Option<f64>,
    /// Host-wide currently runnable entities from /proc/loadavg. Unlike the
    /// one-minute mean, this observes newly started contention immediately.
    pub runnable: Option<usize>,
    /// Host-wide online logical CPUs; zero when unavailable. The load average
    /// is host-wide too, so an affinity/cgroup quota is not this denominator.
    pub cores: usize,
    /// PID-namespace-visible cargo processes. A lone cargo is not affirmative
    /// foreign-build evidence, even when the test executable runs directly.
    pub cargo_procs: Option<usize>,
    /// PID-namespace-visible rustc processes; a test or bench never spawns
    /// rustc itself. This census is narrower than the host-wide load signal.
    pub rustc_procs: Option<usize>,
}

/// Counts running cargo/rustc processes from /proc (None off unix).
#[cfg(unix)]
fn build_process_census() -> (Option<usize>, Option<usize>) {
    let mut cargo = 0usize;
    let mut rustc = 0usize;
    let Ok(entries) = std::fs::read_dir("/proc") else {
        return (None, None);
    };
    for entry in entries {
        let Ok(entry) = entry else {
            return (None, None);
        };
        let name = entry.file_name();
        if !name.to_string_lossy().chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        match std::fs::read_to_string(entry.path().join("comm")) {
            Ok(comm) if comm.trim() == "cargo" => cargo += 1,
            Ok(comm) if comm.trim() == "rustc" => rustc += 1,
            Ok(_) => {}
            // A process may exit during the census; permission/I/O failures
            // cannot establish an absence of compilers.
            Err(error)
                if error.kind() == std::io::ErrorKind::NotFound
                    || error.raw_os_error() == Some(libc::ESRCH) => {}
            Err(_) => return (None, None),
        }
    }
    (Some(cargo), Some(rustc))
}

#[cfg(not(unix))]
fn build_process_census() -> (Option<usize>, Option<usize>) {
    (None, None)
}

fn online_cpu_count(text: &str) -> Option<usize> {
    text.trim()
        .split(',')
        .try_fold(0usize, |count, range| {
            let width = if let Some((first, last)) = range.split_once('-') {
                let first = first.parse::<usize>().ok()?;
                last.parse::<usize>()
                    .ok()?
                    .checked_sub(first)?
                    .checked_add(1)?
            } else {
                range.parse::<usize>().ok()?;
                1
            };
            count.checked_add(width)
        })
        .filter(|count| *count > 0)
}

impl HostContention {
    /// Reads a host-wide snapshot, not an assurance about a whole session.
    /// Unknown inputs cannot establish a quiet acceptance machine.
    pub fn probe() -> Self {
        let load = std::fs::read_to_string("/proc/loadavg").ok();
        let load_avg1 = load
            .as_deref()
            .and_then(|text| text.split_whitespace().next()?.parse().ok());
        let runnable = load.as_deref().and_then(|text| {
            let (running, total) = text.split_whitespace().nth(3)?.split_once('/')?;
            let running = running.parse::<usize>().ok()?;
            let total = total.parse::<usize>().ok()?;
            (total > 0 && running <= total).then_some(running)
        });
        let cores = std::fs::read_to_string("/sys/devices/system/cpu/online")
            .ok()
            .and_then(|text| online_cpu_count(&text))
            .unwrap_or(0);
        let (cargo_procs, rustc_procs) = build_process_census();
        Self {
            load_avg1,
            runnable,
            cores,
            cargo_procs,
            rustc_procs,
        }
    }

    /// Whether every input needed to establish a quiet host was measured.
    pub fn is_measurable(&self) -> bool {
        self.cores > 0
            && self
                .load_avg1
                .is_some_and(|load| load.is_finite() && load >= 0.0)
            && self.runnable.is_some()
            && self.cargo_procs.is_some()
            && self.rustc_procs.is_some()
    }

    /// Affirmative evidence that this host cannot produce quiet-machine wall
    /// percentiles right now: a foreign compiler fleet, or the machine-wide
    /// runqueue stacked past half the core count. Quiet hosts (no compilers,
    /// light load) never trip, so gates never go vacuous there.
    pub fn is_contended(&self) -> bool {
        self.rustc_procs.is_some_and(|count| count > 0)
            || self.cargo_procs.is_some_and(|count| count > 1)
            || self.runnable.is_some_and(|running| {
                self.cores > 0 && running as f64 >= LOAD_TRIP_FRACTION * self.cores as f64
            })
            || self.load_avg1.is_some_and(|load| {
                self.cores > 0 && load.is_finite() && load >= LOAD_TRIP_FRACTION * self.cores as f64
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const QUIET: HostContention = HostContention {
        load_avg1: Some(0.2),
        runnable: Some(1),
        cores: 144,
        cargo_procs: Some(1),
        rustc_procs: Some(0),
    };

    #[test]
    fn online_cpu_ranges_use_host_count() {
        assert_eq!(online_cpu_count("0-143\n"), Some(144));
        assert_eq!(online_cpu_count("0-3,8,10-11"), Some(7));
        assert_eq!(online_cpu_count("3-0"), None);
        assert_eq!(online_cpu_count(""), None);
    }

    #[test]
    fn incomplete_or_invalid_evidence_cannot_prove_quiet() {
        assert!(QUIET.is_measurable());
        assert!(!HostContention { cores: 0, ..QUIET }.is_measurable());
        assert!(
            !HostContention {
                load_avg1: Some(f64::NAN),
                ..QUIET
            }
            .is_measurable()
        );
        assert!(
            !HostContention {
                rustc_procs: None,
                ..QUIET
            }
            .is_measurable()
        );
    }

    #[test]
    fn quiet_hosts_never_label() {
        assert!(!QUIET.is_contended());
    }

    #[test]
    fn absent_evidence_never_labels() {
        let blind = HostContention {
            load_avg1: None,
            runnable: None,
            cargo_procs: None,
            rustc_procs: None,
            ..QUIET
        };
        assert!(!blind.is_contended());
    }

    #[test]
    fn a_foreign_rustc_fleet_labels() {
        assert!(
            HostContention {
                rustc_procs: Some(12),
                ..QUIET
            }
            .is_contended()
        );
    }

    #[test]
    fn foreign_cargo_processes_label() {
        assert!(
            HostContention {
                cargo_procs: Some(3),
                ..QUIET
            }
            .is_contended()
        );
    }

    #[test]
    fn instantaneous_runnable_catches_a_fresh_load_ramp() {
        assert!(
            HostContention {
                runnable: Some(72),
                ..QUIET
            }
            .is_contended()
        );
        assert!(
            !HostContention {
                runnable: Some(71),
                ..QUIET
            }
            .is_contended()
        );
        assert!(
            !HostContention {
                runnable: None,
                ..QUIET
            }
            .is_measurable()
        );
        assert!(
            !HostContention {
                runnable: Some(100),
                cores: 0,
                ..QUIET
            }
            .is_contended()
        );
    }

    #[test]
    fn runqueue_past_half_the_cores_labels() {
        assert!(
            HostContention {
                load_avg1: Some(72.0),
                ..QUIET
            }
            .is_contended()
        );
        assert!(
            !HostContention {
                load_avg1: Some(71.9),
                ..QUIET
            }
            .is_contended()
        );
    }
}
