// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SLURM allocation -> distributed topology mapping.
//!
//! Under an `srun`/`sbatch` allocation every task runs the same `aiperf slurm run`
//! command; the task's role and identity come entirely from the `SLURM_*`
//! environment the allocation injects, not from an operator or a DNS record. This
//! module is the one place that decision lives, kept as pure functions so it is
//! exhaustively unit-testable without a live SLURM allocation:
//!
//! - task rank 0 (`SLURM_PROCID == 0`) is the distributed **controller**;
//! - ranks `1..ntasks` are **worker groups**, worker group `id = rank - 1`, `worker_group_count = ntasks - 1`;
//! - the controller host is the allocation's rank-zero hostname (the first host
//!   of the highest-precedence non-empty nodelist — `SLURM_STEP_NODELIST`, then
//!   `SLURM_NODELIST`, then `SLURM_JOB_NODELIST`). Port selection and safe public
//!   endpoint publication live in [`crate::model::distributed::hub_locator`].
//!
//! The rank-0 node is taken to be the first node of the expanded nodelist. This is
//! SLURM's default block task distribution (task 0 lands on the first node of the
//! allocation); an explicit `AIPERF_SLURM_CONTROLLER_HOST` override is honored first
//! for exotic distributions or user-pinned placement. The step-scoped lists take
//! precedence over the job-wide list so a nested `srun` step (e.g. an orchestrator
//! launching aiperf against a node subset) resolves rank 0 within the step's nodes,
//! not the job's first host.

/// The velo bootstrap port the controller binds and worker groups dial. Shared with the
/// k8s path's `AIPERF_CONTROLLER_PORT` so there is one port convention, not two.
pub const CONTROLLER_PORT_ENV: &str = "AIPERF_CONTROLLER_PORT";

/// Parse the shared [`CONTROLLER_PORT_ENV`] value grammar: a non-empty run of
/// ASCII decimal digits forming a nonzero `u16` (no sign, no surrounding
/// whitespace, no overflow). Both consumers of the variable — the SLURM path
/// ([`crate::model::distributed::hub_locator`]) and the Kubernetes cross-host controller — trim
/// surrounding ASCII whitespace from the environment value and then call this one
/// function, so the variable cannot drift into two grammars. The trim lives at
/// both environment boundaries rather than here so the same function can also
/// validate a strict wire port (a `tcp://HOST:PORT` coordinate). In particular
/// port `0` is refused: it would bind an OS-assigned ephemeral port while the
/// operator-injected service coordinate still routes to the configured port.
pub fn parse_controller_port(raw: &str) -> Result<u16, ControllerPortError> {
    if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return Err(ControllerPortError);
    }
    match raw.parse::<u16>() {
        Ok(port) if port != 0 => Ok(port),
        _ => Err(ControllerPortError),
    }
}

/// A [`CONTROLLER_PORT_ENV`] value did not satisfy [`parse_controller_port`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("expected a nonzero decimal port in 1..=65535")]
pub struct ControllerPortError;

/// Explicit override for the rank-0 (controller) node hostname. Honored before the
/// `SLURM_JOB_NODELIST` first-host derivation, for allocations whose task
/// distribution does not place `SLURM_PROCID == 0` on the first node.
pub const CONTROLLER_HOST_ENV: &str = "AIPERF_SLURM_CONTROLLER_HOST";

/// A resolved SLURM task's place in the distributed topology.
///
/// Constructed from the `SLURM_*` environment via [`SlurmTopology::from_env`] (or
/// [`SlurmTopology::new`] for tests). All role/identity queries are pure functions
/// of `proc_id`, `ntasks`, and the resolved `controller_host`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlurmTopology {
    /// This task's global rank in the allocation (`SLURM_PROCID`).
    proc_id: u32,
    /// The total number of tasks in the allocation (`SLURM_NTASKS`).
    ntasks: u32,
    /// The resolved rank-0 (controller) node hostname.
    controller_host: String,
}

/// Why a SLURM allocation could not be mapped to a distributed topology.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum SlurmTopologyError {
    /// A required `SLURM_*` variable was absent.
    #[error("missing SLURM environment variable `{0}` (is this running under srun/sbatch?)")]
    MissingEnv(&'static str),
    /// A `SLURM_*` variable was present but not a valid integer.
    #[error("SLURM environment variable `{var}` is not an integer: {value:?}")]
    InvalidEnv {
        /// The offending variable name.
        var: &'static str,
        /// Its raw (rejected) value.
        value: String,
    },
    /// The allocation has fewer than two tasks: a distributed run needs one controller
    /// task plus at least one worker group task.
    #[error(
        "SLURM allocation has {0} task(s); a distributed run needs at least 2 \
         (one controller task plus one or more worker-group tasks)"
    )]
    TooFewTasks(u32),
    /// A task's rank is `>= ntasks`, which the allocation should never produce.
    #[error("SLURM_PROCID {proc_id} is out of range for SLURM_NTASKS {ntasks}")]
    RankOutOfRange {
        /// The offending rank.
        proc_id: u32,
        /// The allocation's task count.
        ntasks: u32,
    },
    /// A nodelist variable was present but expanded to no hosts (and no explicit
    /// [`CONTROLLER_HOST_ENV`] override was set).
    #[error(
        "SLURM nodelist {0:?} expanded to no hosts and no \
         AIPERF_SLURM_CONTROLLER_HOST override was set"
    )]
    EmptyNodelist(String),
}

impl SlurmTopology {
    /// Construct and validate a topology from explicit values (test/programmatic
    /// entry). Fails when the allocation is too small or the rank is out of range.
    pub fn new(
        proc_id: u32,
        ntasks: u32,
        controller_host: impl Into<String>,
    ) -> Result<Self, SlurmTopologyError> {
        if ntasks < 2 {
            return Err(SlurmTopologyError::TooFewTasks(ntasks));
        }
        if proc_id >= ntasks {
            return Err(SlurmTopologyError::RankOutOfRange { proc_id, ntasks });
        }
        Ok(Self {
            proc_id,
            ntasks,
            controller_host: controller_host.into(),
        })
    }

    /// Resolve this task's topology from the `SLURM_*` environment.
    ///
    /// Reads `SLURM_PROCID` and `SLURM_NTASKS`, and resolves the controller host
    /// from [`CONTROLLER_HOST_ENV`] if set, otherwise the first host of the expanded
    /// highest-precedence non-empty nodelist (`SLURM_STEP_NODELIST`, then
    /// `SLURM_NODELIST`, then `SLURM_JOB_NODELIST`).
    pub fn from_env() -> Result<Self, SlurmTopologyError> {
        let proc_id = parse_env_u32("SLURM_PROCID")?;
        let ntasks = parse_env_u32("SLURM_NTASKS")?;
        let controller_host = resolve_controller_host_from_env()?;
        Self::new(proc_id, ntasks, controller_host)
    }

    /// This task's global rank (`SLURM_PROCID`).
    pub fn proc_id(&self) -> u32 {
        self.proc_id
    }

    /// The allocation's total task count (`SLURM_NTASKS`).
    pub fn ntasks(&self) -> u32 {
        self.ntasks
    }

    /// The resolved rank-0 (controller) node hostname.
    pub fn controller_host(&self) -> &str {
        &self.controller_host
    }

    /// Whether this task is the distributed controller (rank 0).
    pub fn is_controller(&self) -> bool {
        self.proc_id == 0
    }

    /// The number of worker groups the run is partitioned across: every task except the
    /// controller. Always `>= 1` because [`Self::new`] rejects `ntasks < 2`.
    pub fn worker_group_count(&self) -> u32 {
        self.ntasks - 1
    }

    /// This task's zero-based `worker_group_id`, or `None` for the controller task. Worker group
    /// ranks `1..ntasks` map to ids `0..worker_group_count` so the id space is dense and
    /// tiles exactly, matching [`ModuloWorkerGroupPartition`](crate::model::distributed::ModuloWorkerGroupPartition).
    pub fn worker_group_id(&self) -> Option<u32> {
        (self.proc_id >= 1).then(|| self.proc_id - 1)
    }
}

fn parse_env_u32(var: &'static str) -> Result<u32, SlurmTopologyError> {
    let raw = std::env::var(var).map_err(|_| SlurmTopologyError::MissingEnv(var))?;
    raw.trim()
        .parse()
        .map_err(|_| SlurmTopologyError::InvalidEnv { var, value: raw })
}

/// Nodelist environment variables consulted, in order, to derive the rank-0
/// (controller) host — first non-empty wins.
///
/// An orchestrator (e.g. srt-slurm) that launches aiperf as a nested `srun` **step**
/// scoped to a subset of the job's nodes exposes that step's nodes in
/// `SLURM_STEP_NODELIST` (and its `SLURM_NODELIST` alias), while `SLURM_JOB_NODELIST`
/// stays the job-wide list whose first host is not necessarily where this step's rank
/// 0 landed. The narrower step lists therefore take precedence over the job-wide list;
/// a plain `srun`/`sbatch` allocation (no nested step) sets all three to the same
/// value, so the order is a no-op there.
const NODELIST_ENV_PRECEDENCE: [&str; 3] = [
    "SLURM_STEP_NODELIST",
    "SLURM_NODELIST",
    "SLURM_JOB_NODELIST",
];

/// The `&'static str` reported by [`SlurmTopologyError::MissingEnv`] when none of the
/// [`NODELIST_ENV_PRECEDENCE`] variables (nor the [`CONTROLLER_HOST_ENV`] override) is
/// present.
const NODELIST_ENV_LABEL: &str = "SLURM_STEP_NODELIST/SLURM_NODELIST/SLURM_JOB_NODELIST";

fn resolve_controller_host_from_env() -> Result<String, SlurmTopologyError> {
    resolve_controller_host(|name| std::env::var(name).ok())
}

/// Resolve the rank-zero host with an injected environment lookup. Preserves
/// the explicit host override, then step/alias/job nodelist precedence exactly.
pub fn resolve_controller_host(
    mut lookup: impl FnMut(&str) -> Option<String>,
) -> Result<String, SlurmTopologyError> {
    if let Some(host) = lookup(CONTROLLER_HOST_ENV)
        && !host.trim().is_empty()
    {
        return Ok(host.trim().to_owned());
    }
    // First non-empty nodelist in precedence order supplies the controller host (its
    // first expanded entry). A present-but-empty value is skipped rather than treated
    // as authoritative, so a narrower step list only wins when it actually names nodes.
    let mut last_nonempty_raw = None;
    for var in NODELIST_ENV_PRECEDENCE {
        let Some(raw) = lookup(var) else {
            continue;
        };
        if raw.trim().is_empty() {
            continue;
        }
        // Only the first host is load-bearing here, so resolve it without
        // materializing the rest of the list. Expanding the whole hostlist first
        // made a wide range (`node[0-18446744073709551615]`) allocate every
        // element before reading the one it needed, which never finished.
        if let Some(first) = first_nodelist_host(&raw) {
            return Ok(first);
        }
        last_nonempty_raw = Some(raw);
    }
    match last_nonempty_raw {
        // Present but expanded to no hosts (a malformed hostlist that yielded nothing).
        Some(raw) => Err(SlurmTopologyError::EmptyNodelist(raw)),
        // None of the nodelist variables were set at all.
        None => Err(SlurmTopologyError::MissingEnv(NODELIST_ENV_LABEL)),
    }
}

/// Expand a SLURM `SLURM_JOB_NODELIST` hostlist into concrete hostnames.
///
/// Handles the compressed range/list syntax SLURM emits, e.g.
/// `node01` -> `[node01]`, `node[01-04]` -> `node01..node04`,
/// `node[01-02,05]` -> `node01, node02, node05`, and top-level comma lists such as
/// `node01,gpu[1-2]`. Numeric ranges preserve the zero-padded width of their lower
/// bound (`01-04` -> `01,02,03,04`). Bracketless names pass through verbatim.
///
/// Only the FIRST expanded host is load-bearing for topology (the controller node),
/// and [`resolve_controller_host`] reads exactly that one through
/// [`first_nodelist_host`]. This full expansion exists for the parser's own tests;
/// it is unbounded in the hostlist's own range width, so a caller that only needs
/// the controller node must not use it.
#[cfg(any(test, feature = "test-util"))]
pub fn expand_nodelist(nodelist: &str) -> Vec<String> {
    let mut hosts = Vec::new();
    visit_nodelist_hosts(nodelist, |host| {
        hosts.push(host);
        true
    });
    hosts
}

/// The first host [`expand_nodelist`] would produce, without expanding the rest.
///
/// Stops at the first host, so the cost is independent of the expanded range
/// cardinality: `node[0-18446744073709551615]` still constructs one hostname.
/// It is **not** independent of the encoded input: the top-level comma split
/// still scans the whole string and collects every group before the first is
/// visited, so a long comma-separated tail costs proportionally to its length.
fn first_nodelist_host(nodelist: &str) -> Option<String> {
    let mut first = None;
    visit_nodelist_hosts(nodelist, |host| {
        first = Some(host);
        false
    });
    first
}

/// Visit the hosts of `nodelist` in expansion order, stopping as soon as `visit`
/// returns `false`.
///
/// The single expansion engine behind both [`expand_nodelist`] and
/// [`first_nodelist_host`], so the two can never disagree about which host is
/// first.
fn visit_nodelist_hosts(nodelist: &str, mut visit: impl FnMut(String) -> bool) -> bool {
    for group in split_top_level_commas(nodelist.trim()) {
        if !visit_group(group.trim(), &mut visit) {
            return false;
        }
    }
    true
}

/// Split on commas that are NOT inside a `[...]` bracket group, so a bracketed list
/// like `node[01-04,07]` stays one group while a top-level `a,b` splits into two.
fn split_top_level_commas(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (i, ch) in s.char_indices() {
        match ch {
            '[' => depth += 1,
            ']' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                parts.push(&s[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    if start <= s.len() {
        parts.push(&s[start..]);
    }
    parts.into_iter().filter(|p| !p.is_empty()).collect()
}

/// Expand one comma-free group (a bare host or a single `prefix[ranges]suffix`),
/// visiting each host in order and stopping when `visit` returns `false`.
///
/// Returns `false` once `visit` has asked to stop, so the caller can abandon the
/// remaining groups too.
fn visit_group(group: &str, visit: &mut impl FnMut(String) -> bool) -> bool {
    let Some(open) = group.find('[') else {
        if !group.is_empty() && !visit(group.to_owned()) {
            return false;
        }
        return true;
    };
    let Some(close_rel) = group[open..].find(']') else {
        // Malformed (unclosed bracket): pass through verbatim rather than drop it.
        return visit(group.to_owned());
    };
    let close = open + close_rel;
    let prefix = &group[..open];
    let inner = &group[open + 1..close];
    let suffix = &group[close + 1..];
    for part in inner.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        match part.split_once('-') {
            Some((lo, hi)) => {
                let width = lo.len();
                match (lo.parse::<u64>(), hi.parse::<u64>()) {
                    (Ok(lo), Ok(hi)) if lo <= hi => {
                        for n in lo..=hi {
                            if !visit(format!("{prefix}{n:0width$}{suffix}")) {
                                return false;
                            }
                        }
                    }
                    // Non-numeric or inverted range: emit the literal token so a
                    // malformed nodelist never silently yields zero hosts.
                    _ => {
                        if !visit(format!("{prefix}{part}{suffix}")) {
                            return false;
                        }
                    }
                }
            }
            None => {
                if !visit(format!("{prefix}{part}{suffix}")) {
                    return false;
                }
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    fn host_from(vars: &[(&str, &str)]) -> Result<String, SlurmTopologyError> {
        resolve_controller_host(|name| {
            vars.iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| (*value).to_owned())
        })
    }

    #[test]
    fn parse_controller_port_accepts_only_a_nonzero_decimal_port() {
        for (raw, expected) in [("9500", 9500), ("1", 1), ("65535", 65535), ("09500", 9500)] {
            assert_eq!(parse_controller_port(raw), Ok(expected), "{raw:?}");
        }
        for refused in [
            "",
            "0",
            "+9500",
            "-1",
            " 9500",
            "9500 ",
            "65536",
            "9500.0",
            "not-a-port",
        ] {
            assert_eq!(
                parse_controller_port(refused),
                Err(ControllerPortError),
                "{refused:?}"
            );
        }
    }

    #[test]
    fn controller_host_override_beats_every_nodelist() {
        let host = host_from(&[
            (CONTROLLER_HOST_ENV, "pinned-host"),
            ("SLURM_STEP_NODELIST", "step01"),
            ("SLURM_NODELIST", "node01"),
            ("SLURM_JOB_NODELIST", "job01"),
        ]);
        assert_eq!(host.unwrap(), "pinned-host");
    }

    #[test]
    fn step_nodelist_wins_over_job_nodelist() {
        // A nested `srun` step scoped to a node subset: rank 0 is within the step's
        // nodes, not the job-wide first host.
        let host = host_from(&[
            ("SLURM_STEP_NODELIST", "step[07-09]"),
            ("SLURM_JOB_NODELIST", "job[01-16]"),
        ]);
        assert_eq!(host.unwrap(), "step07");
    }

    #[test]
    fn node_nodelist_used_when_no_step_nodelist() {
        // `SLURM_NODELIST` (the step alias) outranks the job-wide list.
        let host = host_from(&[
            ("SLURM_NODELIST", "alias05"),
            ("SLURM_JOB_NODELIST", "job01"),
        ]);
        assert_eq!(host.unwrap(), "alias05");
    }

    #[test]
    fn job_nodelist_is_the_final_fallback() {
        let host = host_from(&[("SLURM_JOB_NODELIST", "compute[03-06]")]);
        assert_eq!(host.unwrap(), "compute03");
    }

    #[test]
    fn empty_higher_precedence_nodelist_falls_through() {
        // A present-but-empty step list must not shadow a populated job list.
        let host = host_from(&[
            ("SLURM_STEP_NODELIST", ""),
            ("SLURM_NODELIST", "  "),
            ("SLURM_JOB_NODELIST", "job42"),
        ]);
        assert_eq!(host.unwrap(), "job42");
    }

    #[test]
    fn missing_every_nodelist_is_a_missing_env_error() {
        let err = host_from(&[]).unwrap_err();
        assert!(matches!(err, SlurmTopologyError::MissingEnv(_)));
    }

    #[test]
    fn expand_single_bare_host() {
        assert_eq!(expand_nodelist("node01"), vec!["node01"]);
    }

    #[test]
    fn expand_padded_range() {
        assert_eq!(
            expand_nodelist("node[01-04]"),
            vec!["node01", "node02", "node03", "node04"]
        );
    }

    #[test]
    fn expand_range_preserves_lower_bound_width() {
        // Width comes from the lower bound; crossing a decade keeps 3 digits.
        assert_eq!(
            expand_nodelist("nid[008-011]"),
            vec!["nid008", "nid009", "nid010", "nid011"]
        );
    }

    #[test]
    fn expand_mixed_list_and_range_in_brackets() {
        assert_eq!(
            expand_nodelist("node[01-02,05]"),
            vec!["node01", "node02", "node05"]
        );
    }

    #[test]
    fn expand_top_level_comma_list_does_not_split_inside_brackets() {
        assert_eq!(
            expand_nodelist("node[01-02],gpu[3-4]"),
            vec!["node01", "node02", "gpu3", "gpu4"]
        );
    }

    #[test]
    fn expand_top_level_bare_comma_list() {
        assert_eq!(expand_nodelist("c1,c2,c3"), vec!["c1", "c2", "c3"]);
    }

    #[test]
    fn expand_bracket_with_suffix() {
        assert_eq!(expand_nodelist("dgx[1-2]-ib"), vec!["dgx1-ib", "dgx2-ib"]);
    }

    #[test]
    fn expand_first_host_is_controller_node() {
        // The load-bearing property: first expanded host is rank-0's node.
        assert_eq!(
            expand_nodelist("compute[07-10],login01")
                .into_iter()
                .next()
                .unwrap(),
            "compute07"
        );
    }

    #[test]
    fn controller_host_resolution_does_not_expand_the_whole_hostlist() {
        // A hostlist whose range width describes more nodes than could ever
        // exist must still resolve its first host. Expanding the list first
        // allocates one entry per element, so `0-18446744073709551615` (2^64
        // entries) never returns: the controller-host resolution hung instead of
        // reporting the allocation's rank-zero node.
        let host = host_from(&[("SLURM_JOB_NODELIST", "node[0-18446744073709551615]")]);
        assert_eq!(host.unwrap(), "node0");
        // The same holds for a wide-but-plausible range and for a range that is
        // not the first group.
        assert_eq!(
            host_from(&[("SLURM_JOB_NODELIST", "gpu[000000-999999]")]).unwrap(),
            "gpu000000"
        );
        assert_eq!(
            host_from(&[("SLURM_JOB_NODELIST", "login01,node[0-18446744073709551615]")]).unwrap(),
            "login01"
        );
    }

    #[test]
    fn first_host_agrees_with_full_expansion() {
        // One expansion engine: the lazily resolved first host is exactly the
        // first element of the full expansion, for every shape the parser accepts.
        for nodelist in [
            "node01",
            "node[01-04]",
            "node[01-02,05]",
            "node[01-02],gpu[3-4]",
            "c1,c2,c3",
            "dgx[1-2]-ib",
            "node[9-3]",
            "node[abc-def]",
            "a[1-2",
            "  compute[07-10] , login01 ",
        ] {
            assert_eq!(
                first_nodelist_host(nodelist),
                expand_nodelist(nodelist).into_iter().next(),
                "{nodelist:?}"
            );
        }
    }

    #[test]
    fn topology_controller_is_rank_zero() {
        let topo = SlurmTopology::new(0, 4, "node01").unwrap();
        assert!(topo.is_controller());
        assert_eq!(topo.worker_group_count(), 3);
        assert_eq!(topo.worker_group_id(), None);
        assert_eq!(topo.controller_host(), "node01");
    }

    #[test]
    fn topology_worker_groups_map_rank_to_dense_worker_group_id() {
        // ranks 1,2,3 -> worker group ids 0,1,2 over a 4-task allocation (3 worker groups).
        for (proc_id, expected_id) in [(1u32, 0u32), (2, 1), (3, 2)] {
            let topo = SlurmTopology::new(proc_id, 4, "node01").unwrap();
            assert!(!topo.is_controller());
            assert_eq!(topo.worker_group_id(), Some(expected_id));
            assert_eq!(topo.worker_group_count(), 3);
            // Every worker group dials the identical rank-0 coordinate.
            assert_eq!(topo.controller_host(), "node01");
        }
    }

    #[test]
    fn topology_two_task_allocation_is_one_worker_group() {
        // A 2-task allocation is a valid single-worker-group distributed run: rank 0 controls,
        // rank 1 is the sole worker group (dense id 0), both dialing the same coordinate.
        let controller = SlurmTopology::new(0, 2, "n0").unwrap();
        let worker_group = SlurmTopology::new(1, 2, "n0").unwrap();
        assert!(controller.is_controller());
        assert_eq!(controller.worker_group_count(), 1);
        assert_eq!(controller.worker_group_id(), None);
        assert!(!worker_group.is_controller());
        assert_eq!(worker_group.worker_group_count(), 1);
        assert_eq!(worker_group.worker_group_id(), Some(0));
        assert_eq!(controller.controller_host(), worker_group.controller_host());
        assert_eq!(worker_group.controller_host(), "n0");
    }

    #[test]
    fn topology_rejects_single_task_allocation() {
        assert_eq!(
            SlurmTopology::new(0, 1, "n0"),
            Err(SlurmTopologyError::TooFewTasks(1))
        );
    }

    #[test]
    fn topology_rejects_rank_out_of_range() {
        assert_eq!(
            SlurmTopology::new(4, 4, "n0"),
            Err(SlurmTopologyError::RankOutOfRange {
                proc_id: 4,
                ntasks: 4
            })
        );
    }

    #[test]
    fn worker_group_ids_tile_the_worker_group_count_exactly() {
        // The union of every worker group task's id is exactly 0..worker_group_count, disjoint and
        // complete — the invariant ModuloWorkerGroupPartition depends on.
        let ntasks = 6;
        let mut ids: Vec<u32> = (1..ntasks)
            .map(|rank| {
                SlurmTopology::new(rank, ntasks, "n0")
                    .unwrap()
                    .worker_group_id()
                    .unwrap()
            })
            .collect();
        ids.sort_unstable();
        assert_eq!(ids, (0..ntasks - 1).collect::<Vec<_>>());
    }
}
