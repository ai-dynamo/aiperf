// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The handler registry: kopf's `@kopf.on.*` / `@kopf.timer` registrations
//! and their matching rules.
//!
//! Handler ids are external state: kopf persists per-handler progress under
//! `kopf.zalando.org/<id>` annotations, so the Rust registrations must use
//! the Python handler ids verbatim (`on_create`, `on_cancel/spec.cancel`,
//! ...). kopf derives an id from the function name plus the dotted field
//! suffix for field-filtered registrations; the same convention applies
//! here, supplied explicitly at registration.
//!
//! Matching reproduces kopf's two phases (`kopf._core.intents.registries`):
//!
//! * **prematch** — selector + label/annotation filters + field *values* +
//!   the `when` callback. A cause with no prematching handler is blind: no
//!   state is stored for the object (this is how `when=owns_namespace`
//!   gates every handler).
//! * **match** — prematch plus the cause-reason rules (a reasoned handler
//!   only fires for its reason; `initial` handlers only for initial causes
//!   and not on deletion unless marked) and field *changes* (old ≠ new for
//!   field watchers, plus the `old=`/`new=` value filters).
//!
//! A cause dedups handlers by id: the same function registered for both
//! `resume` and a field fires at most once per cause.

use std::rc::Rc;
use std::time::Duration;

use serde_json::Value;

use crate::operator::engine::handler::{Handle, Reason};
use crate::operator::engine::json_paths::{self, FieldPath};

/// A watched resource (kopf's `Selector`, reduced to what the engine
/// matches on: group/version/plural).
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ResourceSelector {
    /// API group (`""` for core/v1).
    pub group: String,
    /// API version.
    pub version: String,
    /// Plural resource name.
    pub plural: String,
    /// The kind (used for the informer's `ApiResource` and event refs).
    pub kind: String,
}

impl ResourceSelector {
    /// A custom-or-core resource selector.
    #[must_use]
    pub fn new(group: &str, version: &str, plural: &str, kind: &str) -> Self {
        Self {
            group: group.to_owned(),
            version: version.to_owned(),
            plural: plural.to_owned(),
            kind: kind.to_owned(),
        }
    }

    /// The AIPerfJob custom resource.
    #[must_use]
    pub fn aiperf_jobs() -> Self {
        use aiperf_core::kubernetes_contracts::vocabulary::cr;
        Self::new(cr::GROUP, cr::VERSION, cr::JOB_PLURAL, cr::JOB_KIND)
    }

    /// The AIPerfSweep custom resource.
    #[must_use]
    pub fn aiperf_sweeps() -> Self {
        use aiperf_core::kubernetes_contracts::vocabulary::cr;
        Self::new(cr::GROUP, cr::VERSION, cr::SWEEP_PLURAL, cr::SWEEP_KIND)
    }

    /// The AIPerfEval custom resource.
    #[must_use]
    pub fn aiperf_evals() -> Self {
        use aiperf_core::kubernetes_contracts::vocabulary::cr;
        Self::new(cr::GROUP, cr::VERSION, cr::EVAL_PLURAL, cr::EVAL_KIND)
    }

    /// Core v1 Pods.
    #[must_use]
    pub fn pods() -> Self {
        Self::new("", "v1", "pods", "Pod")
    }

    /// Core v1 Namespaces — kopf's `references.NAMESPACES` backbone
    /// resource, watched by the namespace observer.
    #[must_use]
    pub fn namespaces() -> Self {
        Self::new("", "v1", "namespaces", "Namespace")
    }

    /// The custom resource definitions themselves — kopf's
    /// `references.CRDS` backbone resource, watched by the resource
    /// observer.
    #[must_use]
    pub fn crds() -> Self {
        Self::new(
            "apiextensions.k8s.io",
            "v1",
            "customresourcedefinitions",
            "CustomResourceDefinition",
        )
    }

    /// The external JobSet resource.
    #[must_use]
    pub fn jobsets() -> Self {
        use aiperf_core::kubernetes_contracts::vocabulary::jobset;
        Self::new(jobset::GROUP, jobset::VERSION, jobset::PLURAL, "JobSet")
    }
}

/// kopf's label/annotation/field filter values: an exact value, or the
/// `PRESENT`/`ABSENT` markers. (Callable filters are not ported: no AIPerf
/// registration uses one, and an opaque closure cannot be validated.)
#[derive(Clone, Debug, PartialEq)]
pub enum ValueFilter {
    /// Exact value equality (JSON `==` with Python's numeric coercion).
    Eq(Value),
    /// kopf's `PRESENT`: the field exists (a present `null` counts).
    Present,
    /// kopf's `ABSENT`: the field does not exist.
    Absent,
}

impl ValueFilter {
    /// Equality against a resolved value, where `None` means absent.
    fn matches(&self, value: Option<&Value>) -> bool {
        match self {
            Self::Eq(expected) => {
                value.is_some_and(|v| crate::operator::engine::essence::json_equal(v, expected))
            }
            Self::Present => value.is_some(),
            Self::Absent => value.is_none(),
        }
    }
}

/// The context a `when=` callback evaluates against.
pub struct FilterContext<'a> {
    /// The object body.
    pub body: &'a Value,
}

impl FilterContext<'_> {
    /// `metadata.namespace` (the `owns_namespace` filter input).
    #[must_use]
    pub fn namespace(&self) -> Option<&str> {
        self.body
            .get("metadata")
            .and_then(|m| m.get("namespace"))
            .and_then(Value::as_str)
    }

    /// `metadata.name`.
    #[must_use]
    pub fn name(&self) -> Option<&str> {
        self.body
            .get("metadata")
            .and_then(|m| m.get("name"))
            .and_then(Value::as_str)
    }

    /// `metadata.labels`.
    #[must_use]
    pub fn labels(&self) -> Option<&serde_json::Map<String, Value>> {
        self.body
            .get("metadata")
            .and_then(|m| m.get("labels"))
            .and_then(Value::as_object)
    }

    /// `metadata.annotations`.
    #[must_use]
    pub fn annotations(&self) -> Option<&serde_json::Map<String, Value>> {
        self.body
            .get("metadata")
            .and_then(|m| m.get("annotations"))
            .and_then(Value::as_object)
    }

    /// The `spec` stanza.
    #[must_use]
    pub fn spec(&self) -> Option<&Value> {
        self.body.get("spec")
    }

    /// The `status` stanza.
    #[must_use]
    pub fn status(&self) -> Option<&Value> {
        self.body.get("status")
    }
}

/// The `when=` callback type (e.g. the namespace-ownership gate).
pub type WhenFilter = Rc<dyn for<'r, 's> Fn(&'r FilterContext<'s>) -> bool>;

/// A delayed re-entry while authority can recover, or `None` when none is needed.
pub type AuthorityRetry = Rc<dyn for<'r, 's> Fn(&'r FilterContext<'s>) -> Option<Duration>>;

/// Label/annotation filters plus the `when` callback (kopf's
/// `MetaFilter`s + `when`).
#[derive(Clone, Default)]
pub struct Filters {
    /// Label filters on the object.
    pub labels: Vec<(String, ValueFilter)>,
    /// Annotation filters on the object.
    pub annotations: Vec<(String, ValueFilter)>,
    /// The `when=` callback (e.g. the namespace-ownership gate).
    pub when: Option<WhenFilter>,
}

impl Filters {
    /// kopf's `prematch` filters: labels, annotations, `when`.
    fn matches(&self, body: &Value) -> bool {
        let labels = body
            .get("metadata")
            .and_then(|m| m.get("labels"))
            .and_then(Value::as_object);
        for (key, filter) in &self.labels {
            if !filter.matches(labels.and_then(|l| l.get(key))) {
                return false;
            }
        }
        let annotations = body
            .get("metadata")
            .and_then(|m| m.get("annotations"))
            .and_then(Value::as_object);
        for (key, filter) in &self.annotations {
            if !filter.matches(annotations.and_then(|a| a.get(key))) {
                return false;
            }
        }
        if let Some(when) = &self.when {
            return when(&FilterContext { body });
        }
        true
    }
}

/// A field watch specification for `on_update(field=)`/`on_field`.
#[derive(Clone, Debug)]
pub struct FieldWatch {
    /// The watched field path.
    pub field: FieldPath,
    /// The old-value filter.
    pub old: Option<ValueFilter>,
    /// The new-value filter.
    pub new: Option<ValueFilter>,
}

/// Timer timing (`interval` / `initial_delay` / `idle`).
#[derive(Clone, Copy, Debug, Default)]
pub struct TimerTiming {
    /// How often the handler fires after a successful run.
    pub interval: Option<Duration>,
    /// Delay before the first invocation.
    pub initial_delay: Option<Duration>,
    /// How long the object must be unchanged before each invocation.
    pub idle: Option<Duration>,
}

/// kopf's `ErrorsMode` for arbitrary (non-kopf) handler failures.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ErrorsMode {
    /// Retry with the backoff (kopf's default for changing/timer handlers).
    #[default]
    Temporary,
    /// Treat as a permanent failure.
    Permanent,
    /// Log and ignore (kopf's default for event handlers).
    Ignored,
}

/// A create/update/delete/resume/field handler registration.
pub struct ChangingHandler {
    /// The handler id (progress-annotation key).
    pub id: String,
    /// The resource this handler serves.
    pub resource: ResourceSelector,
    /// The cause reason it fires for; `None` for a pure field watcher.
    pub reason: Option<Reason>,
    /// The watched field path.
    pub field: Option<FieldPath>,
    /// A value filter on the field (prematch; `value=` in kopf).
    pub value: Option<ValueFilter>,
    /// The old-value filter for a field watcher.
    pub old: Option<ValueFilter>,
    /// The new-value filter for a field watcher.
    pub new: Option<ValueFilter>,
    /// Whether the field must have changed (kopf's field watchers).
    pub field_needs_change: bool,
    /// kopf's `initial` (resume handlers).
    pub initial: bool,
    /// Whether the handler also runs on deletion (`deleted=`).
    pub deleted: bool,
    /// Whether the handler blocks deletion (non-optional delete handlers).
    pub requires_finalizer: bool,
    /// Failure classification for arbitrary errors.
    pub errors: Option<ErrorsMode>,
    /// kopf's `timeout=` for the whole retry sequence.
    pub timeout: Option<Duration>,
    /// kopf's `retries=` limit.
    pub retries: Option<u64>,
    /// kopf's `backoff=` for arbitrary errors.
    pub backoff: Option<Duration>,
    /// Filters.
    pub filters: Filters,
    /// The handler.
    pub handler: Rc<dyn Handle>,
}

/// A low-level event handler registration (`kopf.on.event`): every raw
/// event, no persisted state, errors ignored.
pub struct WatchingHandler {
    /// The handler id.
    pub id: String,
    /// The resource this handler serves.
    pub resource: ResourceSelector,
    /// Filters.
    pub filters: Filters,
    /// The handler.
    pub handler: Rc<dyn Handle>,
}

/// A timer handler registration (`kopf.timer`).
#[derive(Clone)]
pub struct TimerHandler {
    /// The handler id.
    pub id: String,
    /// The resource this handler serves.
    pub resource: ResourceSelector,
    /// How often the handler fires after a successful run.
    pub interval: Option<Duration>,
    /// Delay before the first invocation.
    pub initial_delay: Option<Duration>,
    /// How long the object must be unchanged before each invocation.
    pub idle: Option<Duration>,
    /// Failure classification for arbitrary errors.
    pub errors: Option<ErrorsMode>,
    /// kopf's `timeout=` for a retry sequence.
    pub timeout: Option<Duration>,
    /// kopf's `retries=` limit.
    pub retries: Option<u64>,
    /// kopf's `backoff=` for arbitrary errors.
    pub backoff: Option<Duration>,
    /// Filters.
    pub filters: Filters,
    /// The handler.
    pub handler: Rc<dyn Handle>,
}

/// The cause view used for matching.
pub struct CauseView<'a> {
    /// The resource being processed.
    pub resource: &'a ResourceSelector,
    /// The cause reason.
    pub reason: Reason,
    /// The object body.
    pub body: &'a Value,
    /// The stored essence (absent on creation).
    pub old: Option<&'a Value>,
    /// The current essence.
    pub new: Option<&'a Value>,
    /// Whether the cause is initial (listed before first full handling).
    pub initial: bool,
    /// Whether the object is being deleted.
    pub deleted: bool,
}

fn resolve_optional<'a>(value: Option<&'a Value>, path: &[String]) -> Option<&'a Value> {
    value.and_then(|v| json_paths::resolve(v, path))
}

impl ChangingHandler {
    /// kopf's prematch: filters + field values.
    fn prematch(&self, cause: &CauseView) -> bool {
        if &self.resource != cause.resource {
            return false;
        }
        if !self.filters.matches(cause.body) {
            return false;
        }
        // `_matches_field_values`: the field's current (then old) value must
        // satisfy the filter; no filter at all means any presence matches.
        let Some(field) = &self.field else {
            return true;
        };
        let new_value = resolve_optional(cause.new, field);
        let old_value = resolve_optional(cause.old, field);
        match &self.value {
            None => new_value.is_some() || old_value.is_some(),
            Some(filter) => filter.matches(new_value) || filter.matches(old_value),
        }
    }

    /// kopf's full match: prematch + reason rules + field changes.
    fn matches(&self, cause: &CauseView) -> bool {
        if let Some(reason) = self.reason
            && reason != cause.reason
        {
            return false;
        }
        if self.initial && !cause.initial {
            return false;
        }
        if self.initial && cause.deleted && !self.deleted {
            return false;
        }
        if !self.prematch(cause) {
            return false;
        }
        // `_matches_field_changes`.
        if let Some(field) = &self.field {
            let old_value = resolve_optional(cause.old, field);
            let new_value = resolve_optional(cause.new, field);
            // Python's `!=`, not Rust's: `_matches_field_changes` compares the
            // resolved values with Python equality, where `1 == 1.0`. Rust's
            // `Value` equality is type-strict, so it would fire the field
            // handler for a change Python does not consider one. The engine
            // already defines that equality for filter matching and the
            // diff-base, and this is the same comparison.
            let old_matches = match (old_value, new_value) {
                (Some(old_value), Some(new_value)) => {
                    !crate::operator::engine::essence::json_equal(old_value, new_value)
                }
                (None, None) => false,
                _ => true,
            };
            if self.field_needs_change && !old_matches {
                return false;
            }
            if let Some(filter) = &self.old
                && !filter.matches(old_value)
            {
                return false;
            }
            if let Some(filter) = &self.new
                && !filter.matches(new_value)
            {
                return false;
            }
        }
        true
    }
}

/// The handler registry.
#[derive(Default)]
pub struct HandlerRegistry {
    changing: Vec<ChangingHandler>,
    watching: Vec<WatchingHandler>,
    timers: Vec<TimerHandler>,
    authority: Option<WhenFilter>,
    authority_retry: Option<AuthorityRetry>,
}

impl HandlerRegistry {
    /// An empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Install the operator's current-authority gate (`owns_namespace`) and
    /// its delayed re-entry policy for recoverable authority.
    ///
    /// The per-handler `when=` filters only make an unowned object *blind*:
    /// no handler prematches it. Blindness alone would read as "no handler
    /// requires the finalizer" and release it, finalizing the object without
    /// its delete handler. The reconcile cycle therefore consults this gate
    /// separately and never adds or removes the finalizer of an object it has
    /// no authority over; the operator that does own the namespace finalizes it.
    pub fn set_authority(&mut self, gate: WhenFilter, retry: AuthorityRetry) {
        self.authority = Some(gate);
        self.authority_retry = Some(retry);
    }

    /// Whether this operator currently has authority over `body`. Without an
    /// installed gate every object is in scope (plain kopf semantics).
    #[must_use]
    pub fn has_authority(&self, body: &Value) -> bool {
        self.authority
            .as_ref()
            .is_none_or(|gate| gate(&FilterContext { body }))
    }

    /// Delay before re-evaluating an object whose authority can recover.
    /// Owned objects and scoped objects outside any active claim get no wake.
    #[must_use]
    pub fn authority_retry_delay(&self, body: &Value) -> Option<Duration> {
        self.authority_retry
            .as_ref()
            .and_then(|retry| retry(&FilterContext { body }))
    }

    fn register_changing(&mut self, handler: ChangingHandler) {
        self.changing.push(handler);
    }

    /// `kopf.on.create`.
    pub fn on_create(
        &mut self,
        resource: ResourceSelector,
        id: &str,
        filters: Filters,
        handler: Rc<dyn Handle>,
    ) {
        self.register_changing(ChangingHandler {
            id: id.to_owned(),
            resource,
            reason: Some(Reason::Create),
            field: None,
            value: None,
            old: None,
            new: None,
            field_needs_change: false,
            initial: false,
            deleted: false,
            requires_finalizer: false,
            errors: None,
            timeout: None,
            retries: None,
            backoff: None,
            filters,
            handler,
        });
    }

    /// `kopf.on.update`, optionally field-scoped (`field=` implies the
    /// change requirement and derives kopf's `<id>/<field.dotted>` id
    /// suffix when `id` is not given one explicitly — pass the full id).
    pub fn on_update(
        &mut self,
        resource: ResourceSelector,
        id: &str,
        field: Option<FieldPath>,
        filters: Filters,
        handler: Rc<dyn Handle>,
    ) {
        let field_needs_change = field.is_some();
        self.register_changing(ChangingHandler {
            id: id.to_owned(),
            resource,
            reason: Some(Reason::Update),
            field,
            value: None,
            old: None,
            new: None,
            field_needs_change,
            initial: false,
            deleted: false,
            requires_finalizer: false,
            errors: None,
            timeout: None,
            retries: None,
            backoff: None,
            filters,
            handler,
        });
    }

    /// `kopf.on.delete`. Non-optional delete handlers require the finalizer
    /// (`requires_finalizer=bool(not optional)` in kopf).
    pub fn on_delete(
        &mut self,
        resource: ResourceSelector,
        id: &str,
        optional: bool,
        filters: Filters,
        handler: Rc<dyn Handle>,
    ) {
        self.register_changing(ChangingHandler {
            id: id.to_owned(),
            resource,
            reason: Some(Reason::Delete),
            field: None,
            value: None,
            old: None,
            new: None,
            field_needs_change: false,
            initial: false,
            deleted: false,
            requires_finalizer: !optional,
            errors: None,
            timeout: None,
            retries: None,
            backoff: None,
            filters,
            handler,
        });
    }

    /// `kopf.on.resume` (kopf's `initial=True`).
    pub fn on_resume(
        &mut self,
        resource: ResourceSelector,
        id: &str,
        filters: Filters,
        handler: Rc<dyn Handle>,
    ) {
        self.register_changing(ChangingHandler {
            id: id.to_owned(),
            resource,
            // kopf's `on.resume` carries `reason=None` with `initial=True`,
            // and its match rule is
            // `handler.reason is None or handler.reason == cause.reason`. So a
            // resume registration fires for **any** initial cause — including
            // an initial UPDATE, which is the "cuckoo-style" mix-in kopf
            // describes.
            // Gating it on `Reason::Resume` would run it only for a pure
            // resume, and an object whose essence changed while the operator
            // was down arrives as an initial UPDATE.
            reason: None,
            field: None,
            value: None,
            old: None,
            new: None,
            field_needs_change: false,
            initial: true,
            deleted: false,
            requires_finalizer: false,
            errors: None,
            timeout: None,
            retries: None,
            backoff: None,
            filters,
            handler,
        });
    }

    /// `kopf.on.field` — a pure field watcher (any cause; the field must
    /// have changed).
    pub fn on_field(
        &mut self,
        resource: ResourceSelector,
        id: &str,
        watch: FieldWatch,
        filters: Filters,
        handler: Rc<dyn Handle>,
    ) {
        self.register_changing(ChangingHandler {
            id: id.to_owned(),
            resource,
            reason: None,
            field: Some(watch.field),
            value: None,
            old: watch.old,
            new: watch.new,
            field_needs_change: true,
            initial: false,
            deleted: false,
            requires_finalizer: false,
            errors: None,
            timeout: None,
            retries: None,
            backoff: None,
            filters,
            handler,
        });
    }

    /// `kopf.on.event` — a raw event handler (no state, errors ignored).
    pub fn on_event(
        &mut self,
        resource: ResourceSelector,
        id: &str,
        filters: Filters,
        handler: Rc<dyn Handle>,
    ) {
        self.watching.push(WatchingHandler {
            id: id.to_owned(),
            resource,
            filters,
            handler,
        });
    }

    /// `kopf.timer` — timers always require the finalizer in kopf.
    pub fn on_timer(
        &mut self,
        resource: ResourceSelector,
        id: &str,
        timing: TimerTiming,
        filters: Filters,
        handler: Rc<dyn Handle>,
    ) {
        self.timers.push(TimerHandler {
            id: id.to_owned(),
            resource,
            interval: timing.interval,
            initial_delay: timing.initial_delay,
            idle: timing.idle,
            errors: None,
            timeout: None,
            retries: None,
            backoff: None,
            filters,
            handler,
        });
    }

    /// kopf's `id`-suffix convention for field-scoped registrations:
    /// `"<fn-name>/<field.dotted>"` (the progress-annotation key).
    #[must_use]
    pub fn field_handler_id(base: &str, field: &[String]) -> String {
        format!("{base}/{}", json_paths::dotted(field))
    }

    /// Whether any changing handler serves the resource.
    #[must_use]
    pub fn has_changing_handlers(&self, resource: &ResourceSelector) -> bool {
        self.changing.iter().any(|h| &h.resource == resource)
    }

    /// Whether any watching handler serves the resource.
    #[must_use]
    pub fn has_watching_handlers(&self, resource: &ResourceSelector) -> bool {
        self.watching.iter().any(|h| &h.resource == resource)
    }

    /// Whether any timer serves the resource.
    #[must_use]
    pub fn has_timers(&self, resource: &ResourceSelector) -> bool {
        self.timers.iter().any(|h| &h.resource == resource)
    }

    /// All resources with any handler registration.
    #[must_use]
    pub fn resources(&self) -> Vec<ResourceSelector> {
        let mut seen: Vec<ResourceSelector> = Vec::new();
        for resource in self
            .changing
            .iter()
            .map(|h| &h.resource)
            .chain(self.watching.iter().map(|h| &h.resource))
            .chain(self.timers.iter().map(|h| &h.resource))
        {
            if !seen.contains(resource) {
                seen.push(resource.clone());
            }
        }
        seen
    }

    /// The union of every handler's field path for the resource — kopf's
    /// `get_extra_fields`, which keeps watched `status.*`/`metadata.*`
    /// fields inside the stored essence so their changes are detected.
    #[must_use]
    pub fn extra_fields(&self, resource: &ResourceSelector) -> Vec<FieldPath> {
        let mut fields: Vec<FieldPath> = Vec::new();
        for field in self
            .changing
            .iter()
            .filter(|h| &h.resource == resource)
            .filter_map(|h| h.field.as_ref())
        {
            if !fields.contains(field) {
                fields.push(field.clone());
            }
        }
        fields
    }

    /// All changing handlers registered for the resource (for progress
    /// state loading/purging — kopf's `get_resource_handlers`).
    #[must_use]
    pub fn changing_handlers_for(&self, resource: &ResourceSelector) -> Vec<&ChangingHandler> {
        let mut seen: Vec<&str> = Vec::new();
        self.changing
            .iter()
            .filter(|h| &h.resource == resource)
            .filter(|h| {
                if seen.contains(&h.id.as_str()) {
                    false
                } else {
                    seen.push(&h.id);
                    true
                }
            })
            .collect()
    }

    /// kopf's `ChangingRegistry.prematch`: whether ANY handler could match
    /// this cause's object (ignoring reason/change state).
    #[must_use]
    pub fn prematch(&self, cause: &CauseView) -> bool {
        self.changing
            .iter()
            .filter(|h| &h.resource == cause.resource)
            .any(|h| h.prematch(cause))
    }

    /// kopf's `get_handlers` for a changing cause: matched handlers, deduped
    /// by id (first registration wins), in registration order.
    #[must_use]
    pub fn matched_changing_handlers(&self, cause: &CauseView) -> Vec<&ChangingHandler> {
        let mut seen: Vec<&str> = Vec::new();
        self.changing
            .iter()
            .filter(|h| &h.resource == cause.resource)
            .filter(|h| h.matches(cause))
            .filter(|h| {
                if seen.contains(&h.id.as_str()) {
                    false
                } else {
                    seen.push(&h.id);
                    true
                }
            })
            .collect()
    }

    /// kopf's `requires_finalizer`: any prematching non-optional delete
    /// handler (the finalizer decision ignores the change state).
    #[must_use]
    pub fn changing_requires_finalizer(&self, cause: &CauseView) -> bool {
        self.changing
            .iter()
            .filter(|h| &h.resource == cause.resource)
            .any(|h| h.requires_finalizer && h.prematch(cause))
    }

    /// The matched watching handlers for a raw event (errors ignored, no
    /// dedup by kopf for distinct registrations of one id).
    #[must_use]
    pub fn matched_watching_handlers(
        &self,
        resource: &ResourceSelector,
        body: &Value,
    ) -> Vec<&WatchingHandler> {
        self.watching
            .iter()
            .filter(|h| &h.resource == resource)
            .filter(|h| h.filters.matches(body))
            .collect()
    }

    /// The matched timers for an object (kopf's spawning handlers match on
    /// the same prematch filters).
    #[must_use]
    pub fn matched_timers(&self, resource: &ResourceSelector, body: &Value) -> Vec<&TimerHandler> {
        self.timers
            .iter()
            .filter(|h| &h.resource == resource)
            .filter(|h| h.filters.matches(body))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::operator::engine::handler::handler_fn;
    use serde_json::json;

    fn nop() -> Rc<dyn Handle> {
        handler_fn(|_| Box::pin(async { Ok(None) }))
    }

    struct CauseFixture {
        resource: ResourceSelector,
        body: Value,
        old: Option<Value>,
        new: Option<Value>,
    }

    impl CauseFixture {
        fn new(body: Value, old: Option<Value>, new: Option<Value>) -> Self {
            Self {
                resource: ResourceSelector::aiperf_jobs(),
                body,
                old,
                new,
            }
        }

        fn sweeps(body: Value, old: Option<Value>, new: Option<Value>) -> Self {
            Self {
                resource: ResourceSelector::aiperf_sweeps(),
                body,
                old,
                new,
            }
        }

        fn view(&self, reason: Reason, initial: bool) -> CauseView<'_> {
            CauseView {
                resource: &self.resource,
                reason,
                body: &self.body,
                old: self.old.as_ref(),
                new: self.new.as_ref(),
                initial,
                deleted: matches!(reason, Reason::Delete),
            }
        }
    }

    #[test]
    fn field_handlers_require_a_change_and_match_new_values() {
        let mut registry = HandlerRegistry::new();
        registry.on_field(
            ResourceSelector::aiperf_jobs(),
            "on_x/spec.cancel",
            FieldWatch {
                field: json_paths::parse_field("spec.cancel"),
                old: None,
                new: Some(ValueFilter::Eq(json!(true))),
            },
            Filters::default(),
            nop(),
        );
        let old = json!({"spec": {"cancel": false}});
        let new = json!({"spec": {"cancel": true}});
        let body = json!({"spec": {"cancel": true}});
        let fixture = CauseFixture::new(body.clone(), Some(old), Some(new.clone()));
        assert_eq!(
            registry
                .matched_changing_handlers(&fixture.view(Reason::Update, false))
                .len(),
            1
        );
        // No change → no match.
        let fixture = CauseFixture::new(body.clone(), Some(new.clone()), Some(new.clone()));
        assert!(
            registry
                .matched_changing_handlers(&fixture.view(Reason::Update, false))
                .is_empty()
        );
        // A create with the field present fires the field watcher (old absent).
        let fixture = CauseFixture::new(body, None, Some(new));
        assert_eq!(
            registry
                .matched_changing_handlers(&fixture.view(Reason::Create, false))
                .len(),
            1
        );
    }

    #[test]
    fn resume_handlers_only_fire_on_initial_causes() {
        let mut registry = HandlerRegistry::new();
        registry.on_resume(
            ResourceSelector::aiperf_jobs(),
            "on_resume",
            Filters::default(),
            nop(),
        );
        let essence = json!({"metadata": {"labels": {}}});
        let fixture = CauseFixture::new(
            json!({"metadata": {"name": "x"}}),
            Some(essence.clone()),
            Some(essence.clone()),
        );
        assert_eq!(
            registry
                .matched_changing_handlers(&fixture.view(Reason::Resume, true))
                .len(),
            1
        );
        // Same essence, but not an initial cause → nothing.
        assert!(
            registry
                .matched_changing_handlers(&fixture.view(Reason::Update, false))
                .is_empty()
        );
    }

    #[test]
    fn stacked_registrations_dedup_by_id() {
        let mut registry = HandlerRegistry::new();
        registry.on_resume(
            ResourceSelector::aiperf_sweeps(),
            "on_agg",
            Filters::default(),
            nop(),
        );
        registry.on_field(
            ResourceSelector::aiperf_sweeps(),
            "on_agg",
            FieldWatch {
                field: json_paths::parse_field("status.aggregation.phase"),
                old: None,
                new: Some(ValueFilter::Eq(json!("Complete"))),
            },
            Filters::default(),
            nop(),
        );
        let fixture = CauseFixture::sweeps(
            json!({"status": {"aggregation": {"phase": "Complete"}}}),
            Some(json!({"status": {"aggregation": {"phase": "Running"}}})),
            Some(json!({"status": {"aggregation": {"phase": "Complete"}}})),
        );
        // An initial update matching both registrations runs the handler once.
        let matched = registry.matched_changing_handlers(&fixture.view(Reason::Update, true));
        assert_eq!(matched.len(), 1);
    }

    #[test]
    fn a_resume_registration_mixes_into_an_initial_update() {
        // kopf's `on.resume` is `reason=None, initial=True`, so it fires for
        // any initial cause — its match rule is
        // `handler.reason is None or handler.reason == cause.reason`, and
        // kopf calls this the "cuckoo-style" mix-in. An object
        // whose essence changed while the operator was down arrives as an
        // initial UPDATE, and kopf runs the resume registration for it.
        let mut registry = HandlerRegistry::new();
        registry.on_resume(
            ResourceSelector::aiperf_jobs(),
            "on_resume",
            Filters::default(),
            nop(),
        );
        let fixture = CauseFixture::new(
            json!({"spec": {"changed": true}}),
            Some(json!({"spec": {"changed": false}})),
            Some(json!({"spec": {"changed": true}})),
        );
        let matched = registry.matched_changing_handlers(&fixture.view(Reason::Update, true));
        assert_eq!(
            matched.len(),
            1,
            "a resume registration must run for an initial update"
        );
        // ... and must NOT run for a non-initial update, which is what
        // `initial: true` gates.
        assert!(
            registry
                .matched_changing_handlers(&fixture.view(Reason::Update, false))
                .is_empty()
        );
    }

    #[test]
    fn prematch_gates_on_filters_alone() {
        let mut registry = HandlerRegistry::new();
        registry.on_create(
            ResourceSelector::aiperf_jobs(),
            "on_create",
            Filters {
                annotations: vec![(
                    "aiperf.nvidia.com/benchmark-complete".to_owned(),
                    ValueFilter::Eq(json!("true")),
                )],
                ..Filters::default()
            },
            nop(),
        );
        let body =
            json!({"metadata": {"annotations": {"aiperf.nvidia.com/benchmark-complete": "true"}}});
        let fixture = CauseFixture::new(body, None, None);
        assert!(registry.prematch(&fixture.view(Reason::Create, false)));
        let fixture = CauseFixture::new(json!({"metadata": {"annotations": {}}}), None, None);
        assert!(!registry.prematch(&fixture.view(Reason::Create, false)));
    }
}
