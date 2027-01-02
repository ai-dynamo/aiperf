// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Fixed-size controller-local issuance observations, never server timing.

#[derive(Default)]
pub(super) struct IssuanceCensus {
    first_route_ns: Option<i64>,
    last_route_ns: Option<i64>,
    first_submit_done_ns: Option<i64>,
    last_submit_done_ns: Option<i64>,
    offers_before_first_observed_terminal: u64,
    max_in_flight: usize,
    submit_wait_ns: i64,
    max_submit_wait_ns: i64,
    arrival_attempts: u64,
    max_target_lateness_ns: i64,
}

impl IssuanceCensus {
    pub(super) fn routed(&mut self, at_ns: i64, in_flight: usize, has_observed_terminal: bool) {
        self.first_route_ns.get_or_insert(at_ns);
        self.last_route_ns = Some(at_ns);
        self.max_in_flight = self.max_in_flight.max(in_flight);
        if !has_observed_terminal {
            self.offers_before_first_observed_terminal += 1;
        }
    }

    pub(super) fn submitted(&mut self, start_ns: i64, end_ns: i64) {
        self.first_submit_done_ns.get_or_insert(end_ns);
        self.last_submit_done_ns = Some(end_ns);
        let wait_ns = end_ns.saturating_sub(start_ns).max(0);
        self.submit_wait_ns = self.submit_wait_ns.saturating_add(wait_ns);
        self.max_submit_wait_ns = self.max_submit_wait_ns.max(wait_ns);
    }

    pub(super) fn attempted(&mut self, target_ns: i64, now_ns: i64) {
        self.arrival_attempts += 1;
        self.max_target_lateness_ns = self
            .max_target_lateness_ns
            .max(now_ns.saturating_sub(target_ns));
    }

    pub(super) fn emit(&self, phase: u32, phase_start_ns: i64, issued: u64, is_leased: bool) {
        tracing::info!(
            target: "aiperf_credit_issuance",
            phase,
            phase_start_ns,
            issued,
            is_leased,
            first_route_ns = ?self.first_route_ns,
            last_route_ns = ?self.last_route_ns,
            first_submit_done_ns = ?self.first_submit_done_ns,
            last_submit_done_ns = ?self.last_submit_done_ns,
            offers_before_first_observed_terminal = self.offers_before_first_observed_terminal,
            max_in_flight = self.max_in_flight,
            submit_wait_ns = self.submit_wait_ns,
            max_submit_wait_ns = self.max_submit_wait_ns,
            arrival_attempts = self.arrival_attempts,
            max_target_lateness_ns = self.max_target_lateness_ns,
            "controller credit issuance census"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn census_keeps_controller_custody_and_clock_domains_explicit() {
        let mut census = IssuanceCensus::default();
        census.attempted(100, 102);
        census.routed(102, 1, false);
        census.submitted(102, 105);
        census.attempted(200, 204);
        census.routed(204, 2, false);
        census.submitted(204, 211);
        census.routed(300, 1, true);
        census.submitted(300, 301);
        assert_eq!(census.first_route_ns, Some(102));
        assert_eq!(census.last_route_ns, Some(300));
        assert_eq!(census.first_submit_done_ns, Some(105));
        assert_eq!(census.last_submit_done_ns, Some(301));
        assert_eq!(census.offers_before_first_observed_terminal, 2);
        assert_eq!(census.max_in_flight, 2);
        assert_eq!(census.submit_wait_ns, 11);
        assert_eq!(census.max_submit_wait_ns, 7);
        assert_eq!(census.arrival_attempts, 2);
        assert_eq!(census.max_target_lateness_ns, 4);
    }
}
