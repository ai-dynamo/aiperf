// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! An in-memory fake apiserver for the engine's integration suites.
//!
//! Mirrors the shape of the Python component tests' fake apiserver: an in-memory
//! object store keyed by (namespace, plural, name) with every get/patch
//! recorded so tests can assert call counts, patch shapes, and ordering.
//! The fake applies merge patches (RFC 7386) and JSON patches for real and
//! enforces the resourceVersion precondition, so the engine's
//! conflict-handling branches are exercised truthfully.

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::pin::Pin;
use std::rc::Rc;

use aiperf_kube::operator::engine::error::{ApiRejection, EngineError};
use aiperf_kube::operator::engine::events::EventApi;
use aiperf_kube::operator::engine::namespace_claim::{LeaseStore, LeaseView};
use aiperf_kube::operator::engine::reconcile::ResourceApi;
use serde_json::{Value, json};

/// Which patch endpoint was called.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PatchKind {
    /// Merge-patch on the main resource.
    Merge,
    /// Merge-patch on the status subresource.
    MergeStatus,
    /// JSON patch on the main resource.
    Json,
    /// JSON patch on the status subresource.
    ///
    /// Distinct from [`PatchKind::Json`] because a resource with the status
    /// subresource enabled ignores `.status` writes sent to the main endpoint —
    /// the fake has to model that, or a test cannot tell the two apart.
    JsonStatus,
}

/// One recorded patch call.
#[derive(Clone, Debug)]
pub struct PatchCall {
    /// Object namespace.
    pub namespace: String,
    /// Object name.
    pub name: String,
    /// Which endpoint.
    pub kind: PatchKind,
    /// The patch body.
    pub body: Value,
}

/// The in-memory apiserver.
pub struct FakeApiserver {
    /// Custom resources keyed by (namespace, plural, name).
    pub crs: RefCell<HashMap<(String, String, String), Value>>,
    /// Leases keyed by namespace (the claim's `aiperf-operator` Lease).
    pub leases: RefCell<HashMap<String, Value>>,
    /// Every patch call, in order.
    pub patch_calls: RefCell<Vec<PatchCall>>,
    /// Every posted event (namespace, body), in order.
    pub posted_events: RefCell<Vec<(String, Value)>>,
    /// Scripted status codes for lease reads (e.g. one 404 mid-renewal).
    pub lease_read_failures: RefCell<VecDeque<u16>>,
    /// Every Lease GET, including rejected requests, in order.
    pub lease_read_calls: RefCell<Vec<String>>,
    /// When set, the next `read_lease` snapshots its answer immediately but
    /// delivers it only after this gate opens (a delayed apiserver response).
    pub lease_read_gate: RefCell<Option<tokio::sync::oneshot::Receiver<()>>>,
    /// Scripted status codes for lease creates.
    pub lease_create_failures: RefCell<VecDeque<u16>>,
    /// Scripted status codes for lease merge patches.
    pub lease_patch_failures: RefCell<VecDeque<u16>>,
    /// Scripted status codes for the cluster-wide lease list (the global
    /// operator's `refresh_all`).
    pub lease_list_failures: RefCell<VecDeque<u16>>,
    /// The next LIST snapshots immediately, then waits for this response gate.
    pub lease_list_gate: RefCell<Option<tokio::sync::oneshot::Receiver<()>>>,
    /// Namespaces that exist (create_lease 404s for missing ones).
    pub namespaces: RefCell<Vec<String>>,
    /// Scripted status codes for CR merge patches on the MAIN resource
    /// (e.g. one 403 mid-cycle). Deliberately does not cover the status
    /// subresource: a cycle that writes both would otherwise let the body
    /// merge consume a rejection aimed at the status write.
    pub cr_patch_failures: RefCell<VecDeque<u16>>,
    /// Scripted status codes for CR merge patches on the STATUS subresource.
    /// Kept separate from [`Self::cr_patch_failures`] so a test can reject the
    /// status write specifically and assert that is the request that failed.
    pub cr_status_patch_failures: RefCell<VecDeque<u16>>,
    /// Scripted status codes for JSON patches on the MAIN resource.
    pub json_patch_failures: RefCell<VecDeque<u16>>,
    /// RV bumps to skip JSON-patch application once (a rival write).
    pub json_patch_conflicts: RefCell<u32>,
    /// RV bumps to skip only status-subresource JSON patches.
    pub json_status_patch_conflicts: RefCell<u32>,
    /// The plural this fake serves as a `ResourceApi`.
    plural: String,
}

fn rejection(code: u16, reason: &str) -> EngineError {
    EngineError::Api(ApiRejection {
        code,
        reason: reason.to_owned(),
    })
}

fn next_rv(body: &Value) -> String {
    let current = body
        .get("metadata")
        .and_then(|m| m.get("resourceVersion"))
        .and_then(Value::as_str)
        .and_then(|rv| rv.parse::<u64>().ok())
        .unwrap_or(0);
    (current + 1).to_string()
}

/// RFC 7386 merge (null deletes, objects merge recursively).
pub fn merge_patch_apply(target: &mut Value, patch: &Value) {
    match (target, patch) {
        (Value::Object(target), Value::Object(patch)) => {
            for (key, value) in patch {
                if value.is_null() {
                    target.remove(key);
                } else {
                    merge_patch_apply(target.entry(key.clone()).or_insert(Value::Null), value);
                }
            }
        }
        (target, patch) => *target = patch.clone(),
    }
}

/// RFC 6902 application is atomic, including parent-existence and UID tests.
fn json_patch_apply(target: &mut Value, ops: &[Value]) -> Result<(), EngineError> {
    let patch: json_patch::Patch = serde_json::from_value(Value::Array(ops.to_vec()))
        .map_err(|_| rejection(422, "Invalid patch"))?;
    let mut candidate = target.clone();
    json_patch::patch(&mut candidate, &patch)
        .map_err(|_| rejection(422, "Unprocessable Entity"))?;
    *target = candidate;
    Ok(())
}

impl FakeApiserver {
    /// A fake serving one resource plural.
    #[must_use]
    pub fn new(plural: &str) -> Rc<Self> {
        Rc::new(Self {
            crs: RefCell::new(HashMap::new()),
            leases: RefCell::new(HashMap::new()),
            patch_calls: RefCell::new(Vec::new()),
            posted_events: RefCell::new(Vec::new()),
            lease_read_failures: RefCell::new(VecDeque::new()),
            lease_read_calls: RefCell::new(Vec::new()),
            lease_read_gate: RefCell::new(None),
            lease_create_failures: RefCell::new(VecDeque::new()),
            lease_patch_failures: RefCell::new(VecDeque::new()),
            lease_list_failures: RefCell::new(VecDeque::new()),
            lease_list_gate: RefCell::new(None),
            namespaces: RefCell::new(Vec::new()),
            cr_patch_failures: RefCell::new(VecDeque::new()),
            cr_status_patch_failures: RefCell::new(VecDeque::new()),
            json_patch_failures: RefCell::new(VecDeque::new()),
            json_patch_conflicts: RefCell::new(0),
            json_status_patch_conflicts: RefCell::new(0),
            plural: plural.to_owned(),
        })
    }

    /// Register a CR body.
    pub fn add_cr(&self, namespace: &str, name: &str, body: Value) {
        self.crs.borrow_mut().insert(
            (namespace.to_owned(), self.plural.clone(), name.to_owned()),
            body,
        );
    }

    /// Read a stored CR.
    #[must_use]
    pub fn get_cr(&self, namespace: &str, name: &str) -> Option<Value> {
        self.crs
            .borrow()
            .get(&(namespace.to_owned(), self.plural.clone(), name.to_owned()))
            .cloned()
    }

    /// Patch calls of one kind for one object.
    #[must_use]
    pub fn patch_calls_for(&self, name: &str, kind: PatchKind) -> Vec<Value> {
        self.patch_calls
            .borrow()
            .iter()
            .filter(|call| call.name == name && call.kind == kind)
            .map(|call| call.body.clone())
            .collect()
    }

    /// Patch calls in one namespace, in order. Part of the harness surface
    /// for suites that assert cross-object ordering; currently used by none.
    #[must_use]
    #[allow(dead_code)]
    pub fn patch_calls_in(&self, namespace: &str) -> Vec<PatchCall> {
        self.patch_calls
            .borrow()
            .iter()
            .filter(|call| call.namespace == namespace)
            .cloned()
            .collect()
    }

    /// All patch calls in order.
    #[must_use]
    pub fn patch_kinds(&self, name: &str) -> Vec<PatchKind> {
        self.patch_calls
            .borrow()
            .iter()
            .filter(|call| call.name == name)
            .map(|call| call.kind)
            .collect()
    }

    fn apply(
        &self,
        namespace: &str,
        name: &str,
        kind: PatchKind,
        patch: &Value,
    ) -> Result<Value, EngineError> {
        let key = (namespace.to_owned(), self.plural.clone(), name.to_owned());
        self.patch_calls.borrow_mut().push(PatchCall {
            namespace: namespace.to_owned(),
            name: name.to_owned(),
            kind,
            body: patch.clone(),
        });
        let mut crs = self.crs.borrow_mut();
        let Some(existing) = crs.get_mut(&key) else {
            return Err(rejection(404, "Not Found"));
        };
        let before = existing.clone();
        match kind {
            PatchKind::Merge | PatchKind::MergeStatus => {
                // Each endpoint has its own rejection queue: the recorded call
                // is pushed above, so a test can assert which kind was
                // rejected rather than inferring it from the error alone.
                let queue = match kind {
                    PatchKind::Merge => &self.cr_patch_failures,
                    _ => &self.cr_status_patch_failures,
                };
                if let Some(code) = queue.borrow_mut().pop_front() {
                    return Err(rejection(code, "scripted"));
                }
                merge_patch_apply(existing, patch);
            }
            // A JSON patch aimed at the status subresource applies to the same
            // object as one aimed at the main resource — the difference the
            // real apiserver makes is which FIELDS it persists, and the fake
            // records the kind so a test can assert the right endpoint was
            // used. Modelling the drop would need a per-field split the fake
            // does not have; asserting the endpoint is what catches the defect.
            PatchKind::Json | PatchKind::JsonStatus => {
                let queue = if kind == PatchKind::Json {
                    &self.cr_patch_failures
                } else {
                    &self.cr_status_patch_failures
                };
                if let Some(code) = queue.borrow_mut().pop_front() {
                    return Err(rejection(code, "scripted"));
                }
                if kind == PatchKind::Json
                    && let Some(code) = self.json_patch_failures.borrow_mut().pop_front()
                {
                    return Err(rejection(code, "scripted"));
                }
                if kind == PatchKind::JsonStatus && *self.json_status_patch_conflicts.borrow() > 0 {
                    *self.json_status_patch_conflicts.borrow_mut() -= 1;
                    return Err(rejection(422, "Unprocessable Entity"));
                }
                let is_finalizer_write = patch.as_array().is_some_and(|ops| {
                    ops.iter()
                        .any(|op| op["op"] != "test" && op["path"] == "/metadata/finalizers")
                });
                if is_finalizer_write && *self.json_patch_conflicts.borrow() > 0 {
                    *self.json_patch_conflicts.borrow_mut() -= 1;
                    return Err(rejection(422, "Unprocessable Entity"));
                }
                let ops = patch.as_array().cloned().unwrap_or_default();
                json_patch_apply(existing, &ops)?;
            }
        }
        // Like the apiserver, a no-op patch does not bump the resourceVersion
        // (and generates no watch event).
        if *existing != before {
            let rv = next_rv(existing);
            existing["metadata"]["resourceVersion"] = json!(rv);
        }
        let result = existing.clone();
        // An object whose last finalizer was removed while deleting is gone.
        let finalized = result["metadata"].get("deletionTimestamp").is_some()
            && result["metadata"]
                .get("finalizers")
                .and_then(Value::as_array)
                .is_none_or(|f| f.is_empty());
        if finalized {
            crs.remove(&key);
        }
        Ok(result)
    }
    fn create_lease_inner(&self, namespace: &str, body: Value) -> Result<(), EngineError> {
        if let Some(code) = self.lease_create_failures.borrow_mut().pop_front() {
            return Err(rejection(code, "scripted"));
        }
        if !self.namespaces.borrow().contains(&namespace.to_owned()) {
            return Err(rejection(404, "Not Found"));
        }
        if self.leases.borrow().contains_key(namespace) {
            return Err(rejection(409, "Conflict"));
        }
        let mut body = body;
        body["metadata"]["resourceVersion"] = json!("1");
        self.leases.borrow_mut().insert(namespace.to_owned(), body);
        Ok(())
    }

    fn read_lease_inner(&self, namespace: &str) -> Result<LeaseView, EngineError> {
        if let Some(code) = self.lease_read_failures.borrow_mut().pop_front() {
            return Err(rejection(code, "scripted"));
        }
        match self.leases.borrow().get(namespace).cloned() {
            Some(body) => LeaseView::from_body(&body),
            None => Err(rejection(404, "Not Found")),
        }
    }

    fn replace_lease_inner(&self, namespace: &str, body: Value) -> Result<(), EngineError> {
        let mut leases = self.leases.borrow_mut();
        let Some(existing) = leases.get(namespace) else {
            return Err(rejection(404, "Not Found"));
        };
        let expected = existing["metadata"]["resourceVersion"].clone();
        let got = body["metadata"]["resourceVersion"].clone();
        if expected != got {
            return Err(rejection(409, "Conflict"));
        }
        let mut body = body;
        body["metadata"]["resourceVersion"] = json!(next_rv(existing));
        leases.insert(namespace.to_owned(), body);
        Ok(())
    }

    fn merge_patch_lease_inner(&self, namespace: &str, patch: &Value) -> Result<(), EngineError> {
        if let Some(code) = self.lease_patch_failures.borrow_mut().pop_front() {
            return Err(rejection(code, "scripted"));
        }
        let mut leases = self.leases.borrow_mut();
        let Some(existing) = leases.get_mut(namespace) else {
            return Err(rejection(404, "Not Found"));
        };
        // The resourceVersion precondition: a rival write in the
        // read-then-write window conflicts.
        if let Some(precondition) = patch
            .get("metadata")
            .and_then(|m| m.get("resourceVersion"))
            .and_then(Value::as_str)
            && existing["metadata"]["resourceVersion"].as_str() != Some(precondition)
        {
            return Err(rejection(409, "Conflict"));
        }
        merge_patch_apply(existing, patch);
        let rv = next_rv(existing);
        existing["metadata"]["resourceVersion"] = json!(rv);
        Ok(())
    }
}

impl ResourceApi for FakeApiserver {
    fn patch_merge<'a>(
        &'a self,
        namespace: Option<&'a str>,
        name: &'a str,
        patch: &'a Value,
    ) -> Pin<Box<dyn Future<Output = Result<Value, EngineError>> + 'a>> {
        let result = self.apply(
            namespace.unwrap_or("default"),
            name,
            PatchKind::Merge,
            patch,
        );
        Box::pin(async move { result })
    }

    fn patch_merge_status<'a>(
        &'a self,
        namespace: Option<&'a str>,
        name: &'a str,
        patch: &'a Value,
    ) -> Pin<Box<dyn Future<Output = Result<Value, EngineError>> + 'a>> {
        let result = self.apply(
            namespace.unwrap_or("default"),
            name,
            PatchKind::MergeStatus,
            patch,
        );
        Box::pin(async move { result })
    }

    fn patch_json<'a>(
        &'a self,
        namespace: Option<&'a str>,
        name: &'a str,
        ops: &'a [Value],
    ) -> Pin<Box<dyn Future<Output = Result<Value, EngineError>> + 'a>> {
        let result = self.apply(
            namespace.unwrap_or("default"),
            name,
            PatchKind::Json,
            &Value::Array(ops.to_vec()),
        );
        Box::pin(async move { result })
    }

    fn patch_json_status<'a>(
        &'a self,
        namespace: Option<&'a str>,
        name: &'a str,
        ops: &'a [Value],
    ) -> Pin<Box<dyn Future<Output = Result<Value, EngineError>> + 'a>> {
        let result = self.apply(
            namespace.unwrap_or("default"),
            name,
            PatchKind::JsonStatus,
            &Value::Array(ops.to_vec()),
        );
        Box::pin(async move { result })
    }
}

impl LeaseStore for FakeApiserver {
    fn create_lease<'a>(
        &'a self,
        namespace: &'a str,
        body: Value,
    ) -> Pin<Box<dyn Future<Output = Result<(), EngineError>> + 'a>> {
        let result = self.create_lease_inner(namespace, body);
        Box::pin(async move { result })
    }

    fn read_lease<'a>(
        &'a self,
        namespace: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<LeaseView, EngineError>> + 'a>> {
        self.lease_read_calls
            .borrow_mut()
            .push(namespace.to_owned());
        let result = self.read_lease_inner(namespace);
        let gate = self.lease_read_gate.borrow_mut().take();
        Box::pin(async move {
            if let Some(gate) = gate {
                let _ = gate.await;
            }
            result
        })
    }

    fn replace_lease<'a>(
        &'a self,
        namespace: &'a str,
        body: Value,
    ) -> Pin<Box<dyn Future<Output = Result<(), EngineError>> + 'a>> {
        let result = self.replace_lease_inner(namespace, body);
        Box::pin(async move { result })
    }

    fn merge_patch_lease<'a>(
        &'a self,
        namespace: &'a str,
        patch: &'a Value,
    ) -> Pin<Box<dyn Future<Output = Result<(), EngineError>> + 'a>> {
        let result = self.merge_patch_lease_inner(namespace, patch);
        Box::pin(async move { result })
    }

    fn list_leases(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<(String, LeaseView)>, EngineError>> + '_>> {
        let result: Result<Vec<(String, LeaseView)>, EngineError> =
            if let Some(code) = self.lease_list_failures.borrow_mut().pop_front() {
                Err(rejection(code, "scripted"))
            } else {
                self.leases
                    .borrow()
                    .iter()
                    .map(|(namespace, body)| Ok((namespace.clone(), LeaseView::from_body(body)?)))
                    .collect()
            };
        let gate = self.lease_list_gate.borrow_mut().take();
        Box::pin(async move {
            if let Some(gate) = gate {
                let _ = gate.await;
            }
            result
        })
    }
}

impl EventApi for FakeApiserver {
    fn post_event<'a>(
        &'a self,
        namespace: &'a str,
        body: &'a Value,
    ) -> Pin<Box<dyn Future<Output = Result<(), EngineError>> + 'a>> {
        self.posted_events
            .borrow_mut()
            .push((namespace.to_owned(), body.clone()));
        Box::pin(async move { Ok(()) })
    }
}

use std::future::Future;
