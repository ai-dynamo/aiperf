// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Worker-local envelopes retained by their immutable request metadata owner.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::{Rc, Weak};

use aiperf_core::host_probe::memory_footprint::MemoryFootprintSource;
use aiperf_core::host_probe::memory_footprint::MemoryTracker;
use aiperf_core::model::exchange::endpoint_models::EndpointKey;
use aiperf_core::segment_store::body_plan::BodyPlan;
use anyhow::Result;
use bytes::Bytes;
use serde_json::{Map, Value};

#[derive(Default)]
pub(super) struct EnvelopeSpecs {
    entries: RefCell<HashMap<[u8; 32], Vec<Weak<ProgramEnvelopes>>>>,
}

impl EnvelopeSpecs {
    pub(super) fn intern(
        &self,
        raw_tools: Option<Vec<Value>>,
        raw_system: Option<Vec<Value>>,
        extra_body: Option<Map<String, Value>>,
    ) -> Result<Rc<ProgramEnvelopes>> {
        let identity = Bytes::from(serde_json::to_vec(&(&raw_tools, &raw_system, &extra_body))?);
        let digest = *blake3::hash(&identity).as_bytes();
        let mut entries = self.entries.borrow_mut();
        let bucket = entries.entry(digest).or_default();
        bucket.retain(|entry| entry.strong_count() != 0);
        for entry in bucket.iter().filter_map(Weak::upgrade) {
            // Hashes select a bucket only; exact serialized order remains part
            // of identity because it controls the final request bytes.
            if entry.identity == identity {
                return Ok(entry);
            }
        }
        let entry = Rc::new(ProgramEnvelopes {
            identity,
            raw_tools,
            raw_system,
            extra_body,
            ..ProgramEnvelopes::default()
        });
        bucket.push(Rc::downgrade(&entry));
        Ok(entry)
    }

    pub(super) fn prune(&self) {
        self.entries.borrow_mut().retain(|_, bucket| {
            bucket.retain(|entry| entry.strong_count() != 0);
            !bucket.is_empty()
        });
    }
}

impl MemoryFootprintSource for EnvelopeSpecs {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        let entries = self.entries.borrow();
        tracker.hash_map("graph.request_envelopes.spec_index", &entries);
        for bucket in entries.values() {
            tracker.vector("graph.request_envelopes.spec_bucket", bucket);
            for owner in bucket.iter().filter_map(Weak::upgrade) {
                if tracker.enter_local(&owner) {
                    tracker.inline_value("graph.request_envelopes.spec_owner", owner.as_ref());
                    owner.record_memory(tracker);
                }
            }
        }
    }
}

#[derive(Default)]
struct GenerationSlots {
    // Outer None means uncompiled; inner None means the dialect consumes structure.
    values: [Option<Option<Rc<BodyPlan>>>; 2],
}

/// Cache identity for one compiled envelope.
///
/// The interned `(tools, system, extra-body)` spec does not capture the request
/// shape: the same spec compiles to different bytes per endpoint, per phase, and
/// per whether the envelope's own system field carries the host prompt
/// (`Messages` `system`, `Responses` `instructions`).
///
/// A node whose prompt leads with the system item never reaches this cache: it
/// formats the whole body, so it has no reusable envelope to key. That decision
/// is made by the caller before lookup, which is why no fold flag appears here.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct EnvelopeKey {
    pub(super) endpoint: EndpointKey,
    pub(super) is_warmup: bool,
    /// Whether the envelope's system field carries the host prompt. The host
    /// prompt is constant for a run, so this does not vary in production; it
    /// stays in the key so an envelope compiled without the prompt can never be
    /// returned where the prompt belongs.
    pub(super) carries_host_system: bool,
}

#[derive(Default)]
pub(super) struct ProgramEnvelopes {
    /// Exact serialized (tools, system, extra-body) identity: the complete
    /// envelope context a compiled body depends on, interned per spec.
    pub(super) identity: Bytes,
    pub(super) raw_tools: Option<Vec<Value>>,
    pub(super) raw_system: Option<Vec<Value>>,
    pub(super) extra_body: Option<Map<String, Value>>,
    profiles: RefCell<HashMap<EnvelopeKey, HashMap<String, GenerationSlots>>>,
}

impl ProgramEnvelopes {
    /// Return the cached envelope for this request shape, compiling it once.
    ///
    /// Callers must resolve the whole-body decision first: a node whose prompt
    /// leads with a system item the dialect hoists or merges formats the whole
    /// body and must not consult this cache at all. Checking that here would be
    /// too late for a cache hit, which is exactly how an admission-time envelope
    /// compiled without the program prompt would be reused by a request-time node
    /// that must hoist.
    pub(super) fn get_or_compile(
        &self,
        key: EnvelopeKey,
        model: &str,
        has_limit: bool,
        compile: impl FnOnce() -> Result<Option<BodyPlan>>,
    ) -> Result<Option<Rc<BodyPlan>>> {
        let slot = usize::from(has_limit);
        if let Some(value) = self
            .profiles
            .borrow()
            .get(&key)
            .and_then(|models| models.get(model))
            .and_then(|entry| entry.values[slot].as_ref())
        {
            return Ok(value.clone());
        }
        // Failed compilation never poisons a previously prepared entry.
        let value = compile()?.map(Rc::new);
        self.profiles
            .borrow_mut()
            .entry(key)
            .or_default()
            .entry(model.to_owned())
            .or_default()
            .values[slot] = Some(value.clone());
        Ok(value)
    }
}

impl MemoryFootprintSource for ProgramEnvelopes {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        tracker.shared_bytes("graph.request_envelopes.spec_identity", &self.identity);
        for (name, values) in [
            ("graph.request_envelopes.tools", &self.raw_tools),
            ("graph.request_envelopes.system", &self.raw_system),
        ] {
            if let Some(values) = values {
                tracker.vector(name, values);
                for value in values {
                    tracker.json(name, value);
                }
            }
        }
        if let Some(body) = self.extra_body.as_ref() {
            tracker.table(
                "graph.request_envelopes.extra_body",
                body.len(),
                body.len(),
                std::mem::size_of::<(String, Value)>(),
            );
            for (key, value) in body {
                tracker.string("graph.request_envelopes.extra_body.keys", key);
                tracker.json("graph.request_envelopes.extra_body.values", value);
            }
        }
        let profiles = self.profiles.borrow();
        tracker.hash_map("graph.request_envelopes.profiles", &profiles);
        for models in profiles.values() {
            tracker.hash_map("graph.request_envelopes.models", models);
            for (model, slots) in models {
                tracker.string("graph.request_envelopes.model", model);
                for plan in slots.values.iter().flatten().flatten() {
                    if tracker.enter_local(plan) {
                        tracker.inline_value("graph.request_envelopes.owner", plan.as_ref());
                        plan.record_memory(tracker);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn key(endpoint: u32, is_warmup: bool, carries_host_system: bool) -> EnvelopeKey {
        EnvelopeKey {
            endpoint: EndpointKey::from_index(endpoint),
            is_warmup,
            carries_host_system,
        }
    }

    #[test]
    fn specs_share_exact_values_without_pinning_retired_owners() {
        let specs = EnvelopeSpecs::default();
        let body = || Some(serde_json::from_str(r#"{"temperature":0.7,"seed":42}"#).unwrap());
        let first = specs.intern(None, None, body()).unwrap();
        let same = specs.intern(None, None, body()).unwrap();
        assert!(Rc::ptr_eq(&first, &same));
        let reordered = specs
            .intern(
                None,
                None,
                Some(serde_json::from_str(r#"{"seed":42,"temperature":0.7}"#).unwrap()),
            )
            .unwrap();
        assert!(!Rc::ptr_eq(&first, &reordered));
        let weak = Rc::downgrade(&first);
        drop(first);
        drop(same);
        assert!(weak.upgrade().is_none());
        drop(reordered);
        specs.prune();
        assert!(specs.entries.borrow().is_empty());
    }

    #[test]
    fn inventory_counts_shared_specs_once_and_releases_retired_children() {
        let specs = EnvelopeSpecs::default();
        let mut owners = Vec::new();
        for _ in 0..64 {
            owners.push(
                specs
                    .intern(
                        Some(vec![serde_json::json!({"name":"bash"})]),
                        Some(vec![serde_json::json!({"type":"text","text":"system"})]),
                        Some(serde_json::from_str(r#"{"temperature":0.7}"#).unwrap()),
                    )
                    .unwrap(),
            );
        }
        let plan = owners[0]
            .get_or_compile(key(0, false, false), "m", true, || {
                Ok(Some(BodyPlan::new().str("model", "m")))
            })
            .unwrap()
            .unwrap();
        let before = specs.memory_footprint();
        assert!(before.untracked_owners.is_empty());
        assert!(!before.overflowed);
        assert_eq!(
            before
                .components
                .iter()
                .find(|row| row.name == "graph.request_envelopes.spec_owner")
                .unwrap()
                .elements,
            1
        );
        assert_eq!(
            before
                .components
                .iter()
                .find(|row| row.name == "graph.request_envelopes.owner")
                .unwrap()
                .elements,
            1
        );
        assert!(
            before
                .components
                .iter()
                .any(|row| row.name == "graph.request_envelopes.spec_identity"
                    && row.accounted_bytes > 0)
        );
        eprintln!(
            "AIPERF_ENVELOPE_MEMORY {}",
            serde_json::to_string(&before).unwrap()
        );
        drop(owners);
        specs.prune();
        let after = specs.memory_footprint();
        assert!(
            after
                .components
                .iter()
                .all(|row| !row.name.ends_with("spec_owner")
                    && row.name != "graph.request_envelopes.owner")
        );
        assert!(after.accounted_bytes.unwrap() < before.accounted_bytes.unwrap());
        assert_eq!(plan.literal_field("model"), Some(&serde_json::json!("m")));
    }

    #[test]
    fn spec_hash_collisions_require_an_exact_byte_comparison() {
        let specs = EnvelopeSpecs::default();
        let first = specs.intern(None, None, None).unwrap();
        let body: Option<Map<String, Value>> =
            Some(serde_json::from_str(r#"{"seed":42}"#).unwrap());
        let bytes = serde_json::to_vec(&(None::<Vec<Value>>, None::<Vec<Value>>, &body)).unwrap();
        let digest = *blake3::hash(&bytes).as_bytes();
        specs
            .entries
            .borrow_mut()
            .insert(digest, vec![Rc::downgrade(&first)]);
        let other = specs.intern(None, None, body).unwrap();
        assert!(!Rc::ptr_eq(&first, &other));
        assert_eq!(other.extra_body.as_ref().unwrap()["seed"], 42);
    }

    #[cfg(not(windows))]
    #[test]
    fn prepared_envelope_lookup_allocates_nothing_as_static_fields_grow() {
        use aiperf_core::host_probe::allocation_probe::AllocationProbe;
        for fields in [1, 16, 64, 256] {
            let envelopes = ProgramEnvelopes::default();
            let mut plan = BodyPlan::new();
            for index in 0..fields {
                plan = plan.int(format!("field_{index}"), index);
            }
            let key = key(0, false, false);
            let prepared = envelopes
                .get_or_compile(key, "m", true, || Ok(Some(plan)))
                .unwrap()
                .unwrap();
            let probe = AllocationProbe::start();
            for _ in 0..128 {
                let body = envelopes
                    .get_or_compile(key, "m", true, || panic!("recompiled static fields"))
                    .unwrap()
                    .unwrap();
                std::hint::black_box(body);
            }
            let allocations = probe.finish();
            assert_eq!(allocations.allocation_count, 0, "{fields} fields");
            assert_eq!(allocations.allocated_bytes, 0, "{fields} fields");
            std::hint::black_box(prepared);
        }
    }

    #[test]
    fn reuse_is_scoped_to_profile_phase_model_and_limit_presence() {
        let envelopes = ProgramEnvelopes::default();
        let calls = Cell::new(0);
        let compile = || {
            calls.set(calls.get() + 1);
            Ok(Some(BodyPlan::new().int("seed", 42)))
        };
        let first = envelopes
            .get_or_compile(key(0, false, false), "m", true, compile)
            .unwrap()
            .unwrap();
        let same = envelopes
            .get_or_compile(key(0, false, false), "m", true, || {
                panic!("recompiled static envelope")
            })
            .unwrap()
            .unwrap();
        assert!(Rc::ptr_eq(&first, &same));
        for (endpoint, warmup, model, limit) in [
            (1, false, "m", true),
            (0, true, "m", true),
            (0, false, "n", true),
            (0, false, "m", false),
        ] {
            let other = envelopes
                .get_or_compile(key(endpoint, warmup, false), model, limit, compile)
                .unwrap()
                .unwrap();
            assert!(!Rc::ptr_eq(&first, &other));
        }
        assert_eq!(calls.get(), 5);
    }

    #[test]
    fn host_system_presence_discriminates_the_envelope_cache() {
        let envelopes = ProgramEnvelopes::default();
        // The host prompt is constant for a run, so this key bit does not vary
        // in production; it keeps an envelope compiled without the prompt
        // distinct from one that carries it.
        let without = envelopes
            .get_or_compile(key(0, false, false), "m", true, || {
                Ok(Some(BodyPlan::new().str("model", "m")))
            })
            .unwrap()
            .unwrap();
        let with = envelopes
            .get_or_compile(key(0, false, true), "m", true, || {
                Ok(Some(BodyPlan::new().str("instructions", "host policy")))
            })
            .unwrap()
            .unwrap();
        assert!(
            !Rc::ptr_eq(&without, &with),
            "an envelope carrying the host prompt must not reuse one compiled without it"
        );
    }

    #[test]
    fn unsupported_and_failed_compilation_have_distinct_cache_states() {
        let envelopes = ProgramEnvelopes::default();
        let key = key(0, false, false);
        assert!(
            envelopes
                .get_or_compile(key, "m", true, || Ok(None))
                .unwrap()
                .is_none()
        );
        assert!(
            envelopes
                .get_or_compile(key, "m", true, || panic!("retried unsupported dialect"))
                .unwrap()
                .is_none()
        );
        assert!(
            envelopes
                .get_or_compile(key, "m", false, || anyhow::bail!("invalid request"))
                .is_err()
        );
        assert!(
            envelopes
                .get_or_compile(key, "m", false, || Ok(Some(BodyPlan::new())))
                .unwrap()
                .is_some()
        );
    }
}
