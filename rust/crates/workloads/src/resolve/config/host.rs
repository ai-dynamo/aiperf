// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The command host's part in Config-v2 materialization.
//!
//! Materialization ends by preparing the resolved plan against the plugin
//! registry the command host composes (stock plus the native accuracy and
//! agent workloads) and a detector that fills undeclared defaults and records
//! the launching command line. Both belong to the host, above this layer, so
//! the host registers that one preparation step here instead of this crate
//! depending on it.

use crate::resolve::options::canonical_plan::{PartialCanonicalPlan, PreparedCanonicalRun};
use anyhow::{Result, bail};

/// The command host's preparation of a resolved Config-v2 plan.
pub struct MaterializationHost {
    /// Prepare `plan` against the host-composed registry. The second argument
    /// is the primary model, from which the detector derives the tokenizer
    /// name.
    pub prepare: fn(PartialCanonicalPlan, Option<String>) -> Result<PreparedCanonicalRun>,
}

/// The registered command host. Exactly one entry is valid; materialization
/// fails closed when none or several are linked.
#[linkme::distributed_slice]
pub static MATERIALIZATION_HOSTS: [MaterializationHost];

/// The single registered command host.
pub fn materialization_host() -> Result<&'static MaterializationHost> {
    single_host(&MATERIALIZATION_HOSTS)
}

/// Select the one host from `hosts`, refusing none or several.
fn single_host(hosts: &[MaterializationHost]) -> Result<&MaterializationHost> {
    match hosts {
        [host] => Ok(host),
        [] => bail!("no command host is registered for Config-v2 materialization"),
        hosts => bail!(
            "{} command hosts are registered for Config-v2 materialization; exactly one is allowed",
            hosts.len()
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn refuse(_plan: PartialCanonicalPlan, _model: Option<String>) -> Result<PreparedCanonicalRun> {
        bail!("test host never prepares")
    }

    const HOST: MaterializationHost = MaterializationHost { prepare: refuse };

    #[test]
    fn no_registered_host_fails_closed() {
        let error = single_host(&[]).err().expect("zero hosts must be refused");
        assert_eq!(
            error.to_string(),
            "no command host is registered for Config-v2 materialization"
        );
    }

    #[test]
    fn several_registered_hosts_fail_closed() {
        let error = single_host(&[HOST, HOST])
            .err()
            .expect("two hosts must be refused");
        assert_eq!(
            error.to_string(),
            "2 command hosts are registered for Config-v2 materialization; exactly one is allowed"
        );
    }

    #[test]
    fn exactly_one_host_is_selected() {
        let hosts = [HOST];
        let selected = single_host(&hosts).expect("one host is accepted");
        assert!(std::ptr::eq(selected, &hosts[0]));
    }
}
