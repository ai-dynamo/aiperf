// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Flattened-agent chain detection for Weka traces via hash_id LCP evidence.
//!
//! Untagged agent fan-outs are recorded as interleaved flat top-level requests.
//! This partitions a trace's top-level requests back into per-agent chains and
//! classifies every hash-list divergence as a join seam (same agent continuing
//! after a context edit) or a spawn (a new agent forked from a shared prefix).
//! Phase 1 builds chains greedily (forking on every shrink); phase 2 splices the
//! elected continuation back onto tails whose longer state turned out dead.
//!
//! Alongside the core partition ([`detect_agent_chains`]) and the aux one-shot
//! classifiers, this module carries the interval-grouping helpers
//! ([`worker_group_assignment`]) and the
//! preamble / turn-0 token splitters ([`split_off_preamble_owned`],
//! [`chain_init_tokens`]) that plan assembly consumes.

use std::collections::HashMap;
use std::sync::Arc;

use rustc_hash::FxHashSet;

const EPSILON_SECONDS: f64 = 1e-6;

/// The request fields chain detection depends on (a projection of
/// `WekaNormalRequest`/`WekaStreamingRequest`).
#[derive(Debug, Clone)]
pub struct ChainReq {
    /// Request timestamp in seconds from conversation start.
    pub t: f64,
    /// Server processing time in seconds (interval duration).
    pub api_time: Option<f64>,
    /// Model identifier.
    pub model: String,
    /// KV-cache block hash ids, shared with the source request.
    pub hash_ids: Arc<[i128]>,
    /// Input token count.
    pub input_length: i64,
    /// Output token count.
    pub output_length: i64,
}

/// Interval end in seconds; missing/negative/non-finite `api_time` counts as 0.
fn req_end(req: &ChainReq) -> f64 {
    let duration = match req.api_time {
        Some(d) if d.is_finite() => d,
        _ => 0.0,
    };
    req.t + duration.max(0.0)
}

/// Length of the longest common prefix of two hash slices (Python `_np_lcp` /
/// `longest_common_prefix`).
fn np_lcp(a: &[i128], b: &[i128]) -> i64 {
    let n = a.len().min(b.len());
    for i in 0..n {
        if a[i] != b[i] {
            return i as i64;
        }
    }
    n as i64
}

/// Where a chain split off another chain.
#[derive(Debug, Clone)]
pub struct ChainFork {
    /// Phase-1 index of the chain forked from; `None` = no shared context.
    /// Rewritten to the live (post-splice) chain index by phase 2.
    pub parent_chain: Option<usize>,
    /// Outer index of the tail request T this chain forked from.
    pub fork_outer_idx: Option<i64>,
    /// Blocks shared with T at fork time (LCP).
    pub depth: i64,
    /// `t` of this chain's first request.
    pub fork_time: f64,
}

/// One detected agent: a time-ordered run of requests.
#[derive(Debug, Clone)]
pub struct AgentChain {
    /// The chain's requests as `(outer_idx, request)` in `(t, outer_idx)` order.
    pub requests: Vec<(i64, ChainReq)>,
    /// How this chain came to exist; `None` only for the first chain.
    pub fork: Option<ChainFork>,
    /// Set by phase 2 when this chain was a join-seam continuation.
    pub spliced_into: Option<usize>,
    /// Outer index of the last hash-bearing request (phase-1 state).
    pub tail_outer_idx: i64,
    /// Hash array of the last hash-bearing request (phase-1 state).
    pub tail_hash: Arc<[i128]>,
    /// Interval end of the last hash-bearing request.
    pub tail_end: f64,
    /// Model of the last hash-bearing request (same-model continuation rule).
    pub tail_model: String,
}

impl AgentChain {
    fn empty() -> Self {
        Self {
            requests: Vec::new(),
            fork: None,
            spliced_into: None,
            tail_outer_idx: -1,
            tail_hash: Arc::from([]),
            tail_end: 0.0,
            tail_model: String::new(),
        }
    }
    fn with_fork(fork: ChainFork) -> Self {
        let mut c = Self::empty();
        c.fork = Some(fork);
        c
    }
}

/// Output of [`detect_agent_chains`]. Spliced chains stay in `chains` for
/// fork-history but are excluded from `worker_indices`.
#[derive(Debug, Clone)]
pub struct ChainDetectionResult {
    /// All phase-1 chains, including spliced (dead) ones.
    pub chains: Vec<AgentChain>,
    /// Index of the chain owning the trace's first retained request.
    pub main_index: usize,
    /// Live non-main chains, ordered by first request `(t, outer_idx)`.
    pub worker_indices: Vec<usize>,
    /// Number of join-seam splices performed in phase 2.
    pub seams_merged: i64,
    /// Requests with empty `hash_ids` kept on the main chain as-is.
    pub unclassified_empty_hash: i64,
}

/// Outer index of the chain's last HASH-BEARING request (empty-hash rows are
/// invisible to detection).
fn last_hash_outer_idx(chain: &AgentChain) -> Option<i64> {
    chain
        .requests
        .iter()
        .rev()
        .find(|(_, r)| !r.hash_ids.is_empty())
        .map(|(oi, _)| *oi)
}

/// Chain whose tail is a complete prefix of `h`, ended by `t`, same `model`.
/// Deepest tail wins; ties go to the lowest chain index.
fn find_extension_target(chains: &[AgentChain], h: &[i128], t: f64, model: &str) -> Option<usize> {
    let mut best: Option<usize> = None;
    let mut best_len: i64 = -1;
    let hn = h.len() as i64;
    for (idx, c) in chains.iter().enumerate() {
        let tl = c.tail_hash.len() as i64;
        if tl == 0 || tl > hn || tl <= best_len {
            continue;
        }
        if c.tail_model != model {
            continue;
        }
        if c.tail_end > t + EPSILON_SECONDS {
            continue;
        }
        if c.tail_hash[(tl - 1) as usize] != h[(tl - 1) as usize] {
            continue;
        }
        if h[..tl as usize] == c.tail_hash[..] {
            best = Some(idx);
            best_len = tl;
        }
    }
    best
}

/// Chain tail with the deepest LCP against `h` (ties: deeper tail, then lower
/// index). Returns `(None, 0)` when nothing shares a prefix.
fn max_lcp_chain(chains: &[AgentChain], h: &[i128]) -> (Option<usize>, i64) {
    let mut best_idx: Option<usize> = None;
    let mut best_key = (0i64, 0i64);
    for (idx, c) in chains.iter().enumerate() {
        if c.tail_hash.is_empty() {
            continue;
        }
        let d = np_lcp(&c.tail_hash, h);
        if d == 0 {
            continue;
        }
        let key = (d, c.tail_hash.len() as i64);
        if key > best_key {
            best_idx = Some(idx);
            best_key = key;
        }
    }
    (best_idx, best_key.0)
}

/// Working state for the greedy forward pass (Python `_Phase1State`).
struct Phase1State {
    chains: Vec<AgentChain>,
    chain_of_request: HashMap<i64, usize>,
    forks_by_tail: HashMap<i64, Vec<usize>>,
    req_by_outer: HashMap<i64, ChainReq>,
    unclassified: i64,
}

impl Phase1State {
    fn new() -> Self {
        Self {
            chains: Vec::new(),
            chain_of_request: HashMap::new(),
            forks_by_tail: HashMap::new(),
            req_by_outer: HashMap::new(),
            unclassified: 0,
        }
    }

    fn append(&mut self, chain_idx: usize, outer_idx: i64, req: &ChainReq) {
        let c = &mut self.chains[chain_idx];
        c.requests.push((outer_idx, req.clone()));
        self.chain_of_request.insert(outer_idx, chain_idx);
        if !req.hash_ids.is_empty() {
            c.tail_outer_idx = outer_idx;
            c.tail_hash = req.hash_ids.clone();
            c.tail_end = req_end(req);
            c.tail_model = req.model.clone();
        }
    }

    fn classify(&mut self, outer_idx: i64, req: &ChainReq) {
        self.req_by_outer.insert(outer_idx, req.clone());
        if req.hash_ids.is_empty() {
            // No LCP evidence: keep on the main chain, invisible to tails/forks.
            self.unclassified += 1;
            if self.chains.is_empty() {
                self.chains.push(AgentChain::empty());
            }
            self.chains[0].requests.push((outer_idx, req.clone()));
            self.chain_of_request.insert(outer_idx, 0);
            return;
        }

        let h = req.hash_ids.clone();
        if self.chains.is_empty() {
            self.chains.push(AgentChain::empty());
            self.append(0, outer_idx, req);
            return;
        }
        if let Some(target) = find_extension_target(&self.chains, &h, req.t, &req.model) {
            self.append(target, outer_idx, req);
            return;
        }

        let (parent, depth) = max_lcp_chain(&self.chains, &h);
        if parent.is_none() && self.chains.iter().all(|c| c.tail_hash.is_empty()) {
            // First hash-bearing request while only leading empty-hash rows
            // exist: it IS the main agent — join chain 0.
            self.append(0, outer_idx, req);
            return;
        }
        let fork_outer_idx = parent.map(|p| self.chains[p].tail_outer_idx);
        let fork = ChainFork {
            parent_chain: parent,
            fork_outer_idx,
            depth,
            fork_time: req.t,
        };
        let new_idx = self.chains.len();
        self.chains.push(AgentChain::with_fork(fork));
        self.append(new_idx, outer_idx, req);
        if let Some(foi) = fork_outer_idx
            && depth > 0
        {
            self.forks_by_tail.entry(foi).or_default().push(new_idx);
        }
    }
}

/// Pick the seam continuation among forks registered on a dead tail. Eligibility:
/// positive depth, no temporal overlap with the tail, same model, not seam-blocked.
/// Election: deepest LCP, tie-break earliest `fork_time`, then lowest chain index.
#[allow(clippy::too_many_arguments)]
fn elect_continuation(
    chains: &[AgentChain],
    registered: &[usize],
    t_req: &ChainReq,
    max_gap_seconds: f64,
    min_overlap_ratio: f64,
) -> Option<usize> {
    let t_end = req_end(t_req);
    let tail_blocks = t_req.hash_ids.len() as i64;

    let seam_blocked = |ci: usize, fork: &ChainFork| -> bool {
        if tail_blocks == 0 {
            return false;
        }
        let gap = chains[ci].requests[0].1.t - t_end;
        let overlap = fork.depth as f64 / tail_blocks as f64;
        gap > max_gap_seconds && overlap < min_overlap_ratio
    };

    // (chain index, fork depth, fork time) for each eligible fork.
    let mut candidates: Vec<(usize, i64, f64)> = Vec::new();
    for &ci in registered {
        let c = &chains[ci];
        let fork = match &c.fork {
            Some(f) => f,
            None => continue,
        };
        if fork.depth > 0
            && t_end <= c.requests[0].1.t + EPSILON_SECONDS
            && c.requests[0].1.model == t_req.model
            && !seam_blocked(ci, fork)
        {
            candidates.push((ci, fork.depth, fork.fork_time));
        }
    }
    // max by (depth, -fork_time, -ci): deepest, earliest fork, lowest index.
    candidates
        .into_iter()
        .max_by(|&(a, depth_a, time_a), &(b, depth_b, time_b)| {
            super::cmp_trace_keys(
                &(depth_a, -time_a, -(a as i64)),
                &(depth_b, -time_b, -(b as i64)),
            )
        })
        .map(|(ci, _, _)| ci)
}

/// Re-evaluate non-elected forks against the merged chain's new tail. Returns
/// true when any fork was re-keyed.
#[allow(clippy::too_many_arguments)]
fn rekey_leftover_forks(
    chains: &mut [AgentChain],
    forks_by_tail: &mut HashMap<i64, Vec<usize>>,
    req_by_outer: &HashMap<i64, ChainReq>,
    registered: &[usize],
    elected: usize,
    owner: usize,
    new_tail_outer: i64,
) -> bool {
    let new_tail_hash = req_by_outer[&new_tail_outer].hash_ids.clone();
    let mut rekeyed = false;
    for &ci in registered {
        if ci == elected || chains[ci].spliced_into.is_some() {
            continue;
        }
        let first_hash = chains[ci].requests[0].1.hash_ids.clone();
        let d = np_lcp(&new_tail_hash, &first_hash);
        if d <= 0 {
            continue;
        }
        let Some(fork) = chains[ci].fork.as_mut() else {
            continue;
        };
        fork.fork_outer_idx = Some(new_tail_outer);
        fork.depth = d;
        fork.parent_chain = Some(owner);
        forks_by_tail.entry(new_tail_outer).or_default().push(ci);
        rekeyed = true;
    }
    rekeyed
}

/// Phase 2: splice join-seam continuations onto dead tails.
fn resolve_seams(
    chains: &mut [AgentChain],
    forks_by_tail: &mut HashMap<i64, Vec<usize>>,
    chain_of_request: &mut HashMap<i64, usize>,
    req_by_outer: &HashMap<i64, ChainReq>,
    max_gap_seconds: f64,
    min_overlap_ratio: f64,
) -> i64 {
    let mut alias: HashMap<usize, usize> = HashMap::new();
    fn resolve(alias: &HashMap<usize, usize>, mut i: usize) -> usize {
        while let Some(&next) = alias.get(&i) {
            i = next;
        }
        i
    }

    let mut seams = 0i64;
    // Min-heap of tail keys via a sorted, de-duplicated worklist.
    let mut keys: std::collections::BinaryHeap<std::cmp::Reverse<i64>> = forks_by_tail
        .keys()
        .map(|&k| std::cmp::Reverse(k))
        .collect();
    let mut processed: std::collections::HashSet<i64> = std::collections::HashSet::new();

    while let Some(std::cmp::Reverse(fork_outer_idx)) = keys.pop() {
        if processed.contains(&fork_outer_idx) {
            continue;
        }
        processed.insert(fork_outer_idx);
        let owner = resolve(&alias, chain_of_request[&fork_outer_idx]);
        if last_hash_outer_idx(&chains[owner]) != Some(fork_outer_idx) {
            continue; // longer state was extended -> all forks are spawns
        }
        let registered: Vec<usize> = forks_by_tail[&fork_outer_idx]
            .iter()
            .copied()
            .filter(|&ci| chains[ci].spliced_into.is_none())
            .collect();
        let elected = elect_continuation(
            chains,
            &registered,
            &req_by_outer[&fork_outer_idx],
            max_gap_seconds,
            min_overlap_ratio,
        );
        let elected = match elected {
            Some(e) => e,
            None => continue,
        };
        let target_requests = chains[elected].requests.clone();
        for (oi, _) in &target_requests {
            chain_of_request.insert(*oi, owner);
        }
        chains[owner].requests.extend(target_requests);
        chains[elected].spliced_into = Some(owner);
        alias.insert(elected, owner);
        seams += 1;

        let new_tail_outer = match last_hash_outer_idx(&chains[owner]) {
            Some(x) => x,
            None => continue,
        };
        if rekey_leftover_forks(
            chains,
            forks_by_tail,
            req_by_outer,
            &registered,
            elected,
            owner,
            new_tail_outer,
        ) {
            processed.remove(&new_tail_outer);
            keys.push(std::cmp::Reverse(new_tail_outer));
        }
    }
    seams
}

/// Partition retained top-level requests into per-agent chains.
/// `normals` is `(outer_idx, request)` for each hash-eligible top-level request.
pub fn detect_agent_chains(
    normals: Vec<(i64, ChainReq)>,
    seam_max_gap_seconds: f64,
    seam_min_overlap_ratio: f64,
) -> ChainDetectionResult {
    if normals.is_empty() {
        return ChainDetectionResult {
            chains: Vec::new(),
            main_index: 0,
            worker_indices: Vec::new(),
            seams_merged: 0,
            unclassified_empty_hash: 0,
        };
    }

    // Process in (t, outer_idx) order (stable).
    let mut ordered = normals;
    ordered.sort_by(|a, b| super::cmp_trace_keys(&(a.1.t, a.0), &(b.1.t, b.0)));
    let first_outer = ordered[0].0;

    let mut state = Phase1State::new();
    for (outer_idx, req) in &ordered {
        state.classify(*outer_idx, req);
    }

    let seams = resolve_seams(
        &mut state.chains,
        &mut state.forks_by_tail,
        &mut state.chain_of_request,
        &state.req_by_outer,
        seam_max_gap_seconds,
        seam_min_overlap_ratio,
    );

    // Rewrite surviving forks' parent_chain through the splice alias.
    let alias: HashMap<usize, usize> = state
        .chains
        .iter()
        .enumerate()
        .filter_map(|(i, c)| c.spliced_into.map(|s| (i, s)))
        .collect();
    let resolve = |mut i: usize| {
        while let Some(&n) = alias.get(&i) {
            i = n;
        }
        i
    };
    for c in &mut state.chains {
        if c.spliced_into.is_none()
            && let Some(fork) = &mut c.fork
            && let Some(p) = fork.parent_chain
        {
            fork.parent_chain = Some(resolve(p));
        }
    }

    let main_index = resolve(state.chain_of_request[&first_outer]);
    let mut workers: Vec<usize> = state
        .chains
        .iter()
        .enumerate()
        .filter(|(i, c)| c.spliced_into.is_none() && *i != main_index)
        .map(|(i, _)| i)
        .collect();
    workers.sort_by(|&a, &b| {
        let ra = &state.chains[a].requests[0];
        let rb = &state.chains[b].requests[0];
        super::cmp_trace_keys(&(ra.1.t, ra.0), &(rb.1.t, rb.0))
    });

    ChainDetectionResult {
        chains: state.chains,
        main_index,
        worker_indices: workers,
        seams_merged: seams,
        unclassified_empty_hash: state.unclassified,
    }
}

/// Classify a detected worker chain as an auxiliary one-shot (Python
/// `is_aux_chain`).
#[allow(clippy::too_many_arguments)]
pub fn is_aux_chain(
    requests: &[ChainReq],
    main_peak_isl: i64,
    max_requests: usize,
    isl_ratio: f64,
    isl_floor: i64,
    main_model: Option<&str>,
    cross_model: bool,
) -> bool {
    if requests.is_empty() || requests.len() > max_requests {
        return false;
    }
    let first = &requests[0];
    if cross_model
        && let Some(mm) = main_model
        && first.model != mm
    {
        return true;
    }
    let threshold = isl_floor.max((isl_ratio * main_peak_isl as f64) as i64);
    first.input_length < threshold
}

/// Classify a single-request worker chain as an auxiliary *reduction* call
/// (Python `is_reduction_chain`).
pub fn is_reduction_chain(requests: &[ChainReq], osl_max: i64, ratio: f64, isl_floor: i64) -> bool {
    if osl_max <= 0 || requests.len() != 1 {
        return false;
    }
    let first = &requests[0];
    let osl = first.output_length.max(0);
    if osl <= 0 || osl >= osl_max {
        return false;
    }
    if first.input_length < isl_floor {
        return false;
    }
    first.input_length as f64 > ratio * osl as f64
}

// ---------------------------------------------------------------------------
// Parallel-fan-out grouping + setup-prefix helpers (Python: worker_group_*,
// compute_chain_prefix_blocks, _overlap_components, _observed_group_prefix).
// ---------------------------------------------------------------------------

/// `(t0, t1, first_outer, chain_index)` interval candidate.
type IntervalCand = (f64, f64, i64, usize);

// Requests retained during preamble detection, keyed by their original index.
type IndexedChainRequests = Vec<(i64, ChainReq)>;

/// Total order on `f64` for the active-interval min-heap.
#[derive(PartialEq)]
struct HeapEnd(f64, usize);
impl Eq for HeapEnd {}
impl Ord for HeapEnd {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0).then(self.1.cmp(&other.1))
    }
}
impl PartialOrd for HeapEnd {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Connected components of `[t0, t1)` interval overlap (sweep + union-find).
/// Touching intervals (`end == start`) do not overlap. Component order and
/// within-component order are not defined here; callers re-sort.
fn overlap_components(cands: &[IntervalCand]) -> Vec<Vec<IntervalCand>> {
    if cands.is_empty() {
        return Vec::new();
    }
    let n = cands.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        super::cmp_trace_keys(&(cands[a].0, cands[a].2), &(cands[b].0, cands[b].2))
    });
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    let mut active: std::collections::BinaryHeap<std::cmp::Reverse<HeapEnd>> =
        std::collections::BinaryHeap::new();
    for &i in &order {
        let t0 = cands[i].0;
        while let Some(std::cmp::Reverse(HeapEnd(end, _))) = active.peek() {
            if *end <= t0 {
                active.pop();
            } else {
                break;
            }
        }
        if let Some(std::cmp::Reverse(HeapEnd(_, top_idx))) = active.peek() {
            let a = find(&mut parent, i);
            let b = find(&mut parent, *top_idx);
            parent[a] = b;
        }
        active.push(std::cmp::Reverse(HeapEnd(cands[i].1, i)));
    }
    // Deterministic grouping: iterate in index order; a component's position
    // is the first time its root is seen.
    let mut comps: Vec<Vec<IntervalCand>> = Vec::new();
    let mut comp_of_root: HashMap<usize, usize> = HashMap::new();
    for (i, candidate) in cands.iter().enumerate() {
        let r = find(&mut parent, i);
        let slot = *comp_of_root.entry(r).or_insert_with(|| {
            comps.push(Vec::new());
            comps.len() - 1
        });
        comps[slot].push(*candidate);
    }
    comps
}

/// Assign each worker-group member a `(group, member)` coordinate (Python
/// `worker_group_assignment`). Empty when `group_min <= 0`.
pub fn worker_group_assignment(
    result: &ChainDetectionResult,
    group_min: i64,
) -> HashMap<usize, (i64, i64)> {
    let mut out: HashMap<usize, (i64, i64)> = HashMap::new();
    if group_min <= 0 {
        return out;
    }
    // Bucket workers by fork point (parent_chain, fork_outer_idx).
    let mut buckets: HashMap<(usize, i64), Vec<IntervalCand>> = HashMap::new();
    let mut bucket_order: Vec<(usize, i64)> = Vec::new();
    for &ci in &result.worker_indices {
        let chain = &result.chains[ci];
        let fork = match &chain.fork {
            Some(f) => f,
            None => continue,
        };
        let (Some(parent_chain), Some(fork_outer_idx)) = (fork.parent_chain, fork.fork_outer_idx)
        else {
            continue;
        };
        if fork.depth <= 0 || chain.requests.is_empty() {
            continue;
        }
        let t0 = chain.requests[0].1.t;
        let t1 = chain
            .requests
            .iter()
            .map(|(_, r)| req_end(r))
            .fold(f64::NEG_INFINITY, f64::max);
        let key = (parent_chain, fork_outer_idx);
        if !buckets.contains_key(&key) {
            bucket_order.push(key);
        }
        buckets
            .entry(key)
            .or_default()
            .push((t0, t1, chain.requests[0].0, ci));
    }

    let mut components: Vec<Vec<IntervalCand>> = Vec::new();
    for key in &bucket_order {
        components.extend(overlap_components(&buckets[key]));
    }

    let mut groups: Vec<Vec<IntervalCand>> = components
        .into_iter()
        .filter(|c| c.len() as i64 >= group_min)
        .collect();
    // Sort groups by min (t0, first_outer).
    groups.sort_by(|a, b| {
        // `t0`/`first_outer` are trace timestamps and indices parsed from the
        // recorded trace, never NaN. Groups are non-empty (`group_min > 0`),
        // so every key is `Some`.
        let ka = a.iter().map(|c| (c.0, c.2)).min_by(super::cmp_trace_keys);
        let kb = b.iter().map(|c| (c.0, c.2)).min_by(super::cmp_trace_keys);
        super::cmp_trace_keys(&ka, &kb)
    });

    for (group, mut comp) in groups.into_iter().enumerate() {
        // Same non-NaN invariant as above: trace timestamps/indices, never NaN.
        comp.sort_by(|a, b| super::cmp_trace_keys(&(a.0, a.2), &(b.0, b.2)));
        for (member, (_, _, _, ci)) in comp.into_iter().enumerate() {
            out.insert(ci, (group as i64, member as i64));
        }
    }
    out
}

/// Position of the eligible preamble request, or `None` when the earliest
/// request is not eligible to be split off.
fn preamble_position(
    normals: &[(i64, ChainReq)],
    title_gen_max_output_tokens: i64,
) -> Option<usize> {
    if normals.len() < 2 {
        return None;
    }
    // Order positions, not copied requests: nothing here needs an owned request.
    let mut order: Vec<usize> = (0..normals.len()).collect();
    // `t` and `outer_idx` are trace-derived timestamps/indices, never NaN.
    order.sort_by(|&a, &b| {
        super::cmp_trace_keys(
            &(normals[a].1.t, normals[a].0),
            &(normals[b].1.t, normals[b].0),
        )
    });
    let first = order[0];
    let req = &normals[first].1;
    if req.hash_ids.is_empty() {
        return None;
    }
    let rest = &order[1..];
    let shares_prefix = rest
        .iter()
        .filter(|&&index| !normals[index].1.hash_ids.is_empty())
        .any(|&index| np_lcp(&req.hash_ids, &normals[index].1.hash_ids) > 0);
    if shares_prefix {
        return None;
    }
    if req.output_length > title_gen_max_output_tokens {
        let mut other_blocks: FxHashSet<i128> = FxHashSet::default();
        for &index in rest {
            other_blocks.extend(normals[index].1.hash_ids.iter().copied());
        }
        if req.hash_ids.iter().any(|h| other_blocks.contains(h)) {
            return None;
        }
    }
    Some(first)
}

/// Pull leading throwaway requests (e.g. Claude Code title generation) off the
/// front before chain detection (Python `_split_off_preamble`).
///
/// Only the single earliest request is eligible, and only if its hash list
/// shares no common prefix (zero LCP) with any other retained request AND it is
/// either small (`output <= title_gen_max`) or fully block-disjoint. Returns
/// `(preamble, rest)` in original outer-index order.
/// Consumes requests without cloning them; the ineligible path returns the
/// original list unchanged.
pub fn split_off_preamble_owned(
    mut normals: Vec<(i64, ChainReq)>,
    title_gen_max_output_tokens: i64,
) -> (IndexedChainRequests, IndexedChainRequests) {
    let Some(first) = preamble_position(&normals, title_gen_max_output_tokens) else {
        return (Vec::new(), normals);
    };
    let preamble = normals.remove(first);
    // Equivalent to sorting positions by (t, outer_idx), then stably sorting
    // the remainder by outer_idx. Preserve timestamp order for duplicate indices
    // and original input order when both keys tie.
    normals.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| super::cmp_trace_keys(&a.1.t, &b.1.t))
    });
    (vec![preamble], normals)
}

/// `(tool_tokens, system_tokens)` for a derived chain's turn 0 (Python
/// `_chain_init_tokens`). Declared counts apply only when the chain's first
/// request provably starts with the same declared-prefix blocks as the base;
/// otherwise `(0, 0)` (the system role is never fabricated).
pub fn chain_init_tokens(
    tool_tokens: i64,
    system_tokens: i64,
    block_size: i64,
    base_first_hash: &[i128],
    chain_first_hash: &[i128],
) -> (i64, i64) {
    let sum = tool_tokens + system_tokens;
    let declared_blocks = if sum <= 0 {
        0
    } else {
        (sum + block_size - 1) / block_size
    };
    let declared_covered = declared_blocks > 0
        && chain_first_hash.len() as i64 >= declared_blocks
        && base_first_hash.len() as i64 >= declared_blocks
        && chain_first_hash[..declared_blocks as usize]
            == base_first_hash[..declared_blocks as usize];
    if declared_covered {
        (tool_tokens, system_tokens)
    } else {
        (0, 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(t: f64, model: &str, hash_ids: &[i128]) -> ChainReq {
        ChainReq {
            t,
            api_time: Some(0.1),
            model: model.to_string(),
            hash_ids: hash_ids.into(),
            input_length: hash_ids.len() as i64 * 4,
            output_length: 4,
        }
    }

    #[test]
    fn owned_preamble_split_matches_cloning_order_and_content() {
        let unsorted = vec![
            (4, req(3.0, "later", &[1, 2])),
            (9, req(0.0, "preamble", &[99])),
            (4, req(1.0, "earlier", &[1])),
            (2, req(2.0, "lower-index", &[1, 3])),
            (4, req(1.0, "timestamp-tie", &[1, 4])),
        ];
        let mut long_disjoint = unsorted.clone();
        long_disjoint[1].1.output_length = 100;
        let mut long_overlap = long_disjoint.clone();
        long_overlap[1].1.hash_ids = [99, 1].into();
        let mut shared_prefix = unsorted.clone();
        shared_prefix[1].1.hash_ids = [1].into();
        let mut empty_hash = unsorted.clone();
        empty_hash[1].1.hash_ids = [].into();
        for normals in [
            unsorted,
            long_disjoint,
            long_overlap,
            shared_prefix,
            empty_hash,
            vec![(0, req(0.0, "single", &[1]))],
            Vec::new(),
        ] {
            // Compute the reference ordering with two stable position sorts,
            // independently of the owned reorder below.
            let expected = match preamble_position(&normals, 4) {
                None => (Vec::new(), normals.clone()),
                Some(first) => {
                    let mut order: Vec<usize> = (0..normals.len()).collect();
                    order.sort_by(|&a, &b| {
                        (normals[a].1.t, normals[a].0)
                            .partial_cmp(&(normals[b].1.t, normals[b].0))
                            .unwrap()
                    });
                    assert_eq!(order.remove(0), first);
                    order.sort_by_key(|&i| normals[i].0);
                    (
                        vec![normals[first].clone()],
                        order.into_iter().map(|i| normals[i].clone()).collect(),
                    )
                }
            };
            let model_storage: Vec<_> = normals.iter().map(|(_, r)| r.model.as_ptr()).collect();
            let actual = split_off_preamble_owned(normals, 4);
            for (actual, expected) in [(&actual.0, &expected.0), (&actual.1, &expected.1)] {
                assert_eq!(actual.len(), expected.len());
                for ((oi, r), (expected_oi, expected_r)) in actual.iter().zip(expected) {
                    assert_eq!(oi, expected_oi);
                    assert_eq!(r.t, expected_r.t);
                    assert_eq!(r.api_time, expected_r.api_time);
                    assert_eq!(r.model, expected_r.model);
                    assert_eq!(r.hash_ids, expected_r.hash_ids);
                    assert_eq!(r.input_length, expected_r.input_length);
                    assert_eq!(r.output_length, expected_r.output_length);
                    assert!(model_storage.contains(&r.model.as_ptr()));
                }
            }
        }
    }

    #[test]
    fn request_and_tail_share_hash_storage() {
        let request = req(0.0, "m", &[i128::MAX, 7]);
        let result = detect_agent_chains(vec![(0, request.clone())], 3600.0, 0.5);
        let chain = &result.chains[result.main_index];
        assert!(Arc::ptr_eq(
            &request.hash_ids,
            &chain.requests[0].1.hash_ids
        ));
        assert!(Arc::ptr_eq(&request.hash_ids, &chain.tail_hash));
    }

    #[test]
    fn single_chain_extension() {
        // Each request is a full prefix of the next, same model -> one chain.
        let normals = vec![
            (0, req(0.0, "m", &[1])),
            (1, req(1.0, "m", &[1, 2])),
            (2, req(2.0, "m", &[1, 2, 3])),
        ];
        let r = detect_agent_chains(normals, 3600.0, 0.5);
        assert_eq!(r.worker_indices.len(), 0);
        assert_eq!(r.chains[r.main_index].requests.len(), 3);
    }

    #[test]
    fn divergence_without_pullback_is_a_seam() {
        // r1 shares only prefix [1] then diverges; nothing later pulls back to
        // the longer pre-shrink state, so it elects as a join seam (one chain).
        let normals = vec![(0, req(0.0, "m", &[1, 2])), (1, req(1.0, "m", &[1, 9]))];
        let r = detect_agent_chains(normals, 3600.0, 0.5);
        assert_eq!(r.worker_indices.len(), 0);
        assert_eq!(r.seams_merged, 1);
    }

    #[test]
    fn divergence_with_future_pullback_spawns_worker() {
        // r1 diverges from [1,2]; r2 later EXTENDS the longer state [1,2,3],
        // proving r1 was a separate spawned agent, not a continuation.
        let normals = vec![
            (0, req(0.0, "m", &[1, 2])),
            (1, req(1.0, "m", &[1, 9])),
            (2, req(2.0, "m", &[1, 2, 3])),
        ];
        let r = detect_agent_chains(normals, 3600.0, 0.5);
        assert_eq!(r.worker_indices.len(), 1);
        assert_eq!(r.seams_merged, 0);
    }

    #[test]
    fn empty_hash_rows_stay_on_main() {
        let normals = vec![
            (0, req(0.0, "m", &[1])),
            (1, req(1.0, "m", &[])),
            (2, req(2.0, "m", &[1, 2])),
        ];
        let r = detect_agent_chains(normals, 3600.0, 0.5);
        assert_eq!(r.unclassified_empty_hash, 1);
    }

    #[test]
    fn aux_and_reduction_classifiers() {
        let small = vec![req(0.0, "haiku", &[1])];
        assert!(is_aux_chain(&small, 1000, 3, 0.1, 50, Some("opus"), true));
        let reduce = vec![ChainReq {
            t: 0.0,
            api_time: None,
            model: "m".into(),
            hash_ids: Arc::from([1, 2, 3]),
            input_length: 1000,
            output_length: 5,
        }];
        assert!(is_reduction_chain(&reduce, 50, 10.0, 100));
    }
}
