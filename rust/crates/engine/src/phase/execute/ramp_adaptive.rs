// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Ramp drivers, adaptive control, model selection, and tokenizer helpers.

use crate::kernel::preparation::load_local_tokenizer_with_name_or_path;
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::request_execution::token_accounting::RecordTokenAccounting;
use aiperf_core::tokenizers::ServerTokenizer;
use anyhow::Result;
use std::collections::BTreeMap;
use std::sync::Arc;

/// Build the tokenizer selected by a protocol-v2 [`TokenizerSpec`].
///
/// A populated `server_url` selects the [`ServerTokenizer`], which offloads
/// tokenization to the inference server; the spec `name` then carries only the
/// model selector forwarded to that server. Otherwise the local built-in /
/// Hugging Face resolution in [`load_local_tokenizer_with_name_or_path`]
/// applies, under the default binding's `TokenizerBindingIdentity::name_or_path`.
pub fn build_tokenizer(
    spec: &aiperf_core::protocol::protocol_dto::TokenizerSpec,
) -> Result<Arc<dyn TextTokenizer>> {
    use aiperf_core::model::report::oracle_log::tokenizer::ResponseTokenizerPreparing;
    use aiperf_core::model::report::oracle_log::tokenizer::ResponseTokenizerReady;
    aiperf_core::oracle_log!(ResponseTokenizerPreparing);
    let tokenizer = build_tokenizer_named(spec, &spec.name, spec.identity.name_or_path.as_deref())?;
    aiperf_core::oracle_log!(ResponseTokenizerReady);
    Ok(tokenizer)
}

/// Build one tokenizer from `spec`'s acquisition policy under the given name.
///
/// `name` is the spec's own name for the run default, or one of the per-model
/// names in `TokenizerSpec::per_model` (already resolved to a local source
/// unless the policy is server-side, where `lower` leaves them as authored
/// model selectors). A server-side tokenizer forwards `name` as the model
/// selector, so a multi-model run asks the server to tokenize each model with
/// that model's own vocabulary. A local source loads under the binding's
/// `name_or_path`, so each model's tokenizer class follows its resolved name.
fn build_tokenizer_named(
    spec: &aiperf_core::protocol::protocol_dto::TokenizerSpec,
    name: &str,
    name_or_path: Option<&str>,
) -> Result<Arc<dyn TextTokenizer>> {
    if let Some(server_url) = spec.server_url.as_deref() {
        let model = (name != "builtin").then(|| name.to_owned());
        Ok(Arc::new(ServerTokenizer::new(server_url, model)?))
    } else {
        Ok(load_local_tokenizer_with_name_or_path(
            Some(name),
            name_or_path,
        )?)
    }
}

/// Build the run's per-wire-model tokenizers from `TokenizerSpec::per_model`.
///
/// The oracle loads one tokenizer per model in a multi-model run
/// (`InferenceResultParser.configure` keys `self.tokenizers` by wire model
/// name), each under `TokenizerConfig.get_tokenizer_name_for_model(model)`:
/// the explicit `tokenizer.name` when one is authored, else the model's own
/// name. The authored-name case is already collapsed into `spec.name` by the
/// run projection, which then leaves `per_model` empty. Each distinct
/// `(source, name_or_path)` binding is loaded once and shared, so N models that
/// resolve to one tokenizer pay one load, while a repository id and the local
/// path of its own snapshot stay distinct.
///
/// Returns an empty map when the run has no per-model table, which keeps the
/// single-tokenizer path allocation-free.
///
/// The caller has already emitted the response-tokenizer log pair for the run
/// default; each extra load reports itself through the loader's own
/// `TokenizerLoading`/`TokenizerLoaded` records, so this adds no second pair.
pub fn build_model_tokenizers(
    spec: &aiperf_core::protocol::protocol_dto::TokenizerSpec,
    default: &Arc<dyn TextTokenizer>,
) -> Result<BTreeMap<String, Arc<dyn TextTokenizer>>> {
    if spec.per_model.is_empty() {
        return Ok(BTreeMap::new());
    }
    let mut loaded: BTreeMap<(&str, Option<&str>), Arc<dyn TextTokenizer>> = BTreeMap::new();
    loaded.insert(
        (spec.name.as_str(), spec.identity.name_or_path.as_deref()),
        default.clone(),
    );
    let mut by_model = BTreeMap::new();
    for (model, name) in &spec.per_model {
        let binding = (name.as_str(), spec.model_name_or_path(model));
        let tokenizer = match loaded.get(&binding) {
            Some(tokenizer) => tokenizer.clone(),
            None => {
                let tokenizer = build_tokenizer_named(spec, binding.0, binding.1)?;
                loaded.insert(binding, tokenizer.clone());
                tokenizer
            }
        };
        by_model.insert(model.clone(), tokenizer);
    }
    // A model that resolves to the run default needs no override: the default
    // is already the fallback, so dropping it keeps a single-model run's table
    // empty and every dispatch on the allocation-free path.
    by_model.retain(|_, tokenizer| !Arc::ptr_eq(tokenizer, default));
    Ok(by_model)
}

/// Post-response token accounting for one native live run.
///
/// Client ISL is counted from the exact sent body after its response, through
/// the endpoint's own input extraction, matching Python's record-processor
/// `compute_input_token_count` (chat templates included when configured).
/// Nothing is counted before a request is sent.
pub fn record_token_accounting(
    tokenizer: Arc<dyn TextTokenizer>,
    apply_chat_template: bool,
) -> RecordTokenAccounting {
    RecordTokenAccounting::endpoint(tokenizer, apply_chat_template)
}

/// Post-response token accounting for a run that may serve several wire models.
///
/// `by_model` comes from [`build_model_tokenizers`]; an empty map yields the
/// same single-tokenizer accounting as [`record_token_accounting`].
pub fn record_model_token_accounting(
    tokenizer: Arc<dyn TextTokenizer>,
    by_model: BTreeMap<String, Arc<dyn TextTokenizer>>,
    apply_chat_template: bool,
) -> RecordTokenAccounting {
    let default = record_token_accounting(tokenizer, apply_chat_template);
    if by_model.is_empty() {
        return default;
    }
    let by_model: BTreeMap<String, RecordTokenAccounting> = by_model
        .into_iter()
        .map(|(model, tokenizer)| {
            (
                model,
                record_token_accounting(tokenizer, apply_chat_template),
            )
        })
        .collect();
    default.with_models(by_model)
}

#[cfg(test)]
mod tokenizer_selection_tests {
    use super::*;
    use aiperf_core::protocol::protocol_dto::TokenizerSpec;

    fn spec(name: &str, per_model: &[(&str, &str)]) -> TokenizerSpec {
        TokenizerSpec {
            name: name.to_owned(),
            apply_chat_template: false,
            server_url: None,
            per_model: per_model
                .iter()
                .map(|(model, tokenizer)| ((*model).to_owned(), (*tokenizer).to_owned()))
                .collect(),
            identity: Default::default(),
            per_model_identity: Default::default(),
        }
    }

    /// A run with no per-model table builds no overrides, so every dispatch
    /// resolves to the run's single tokenizer.
    #[test]
    fn absent_per_model_table_builds_no_overrides() {
        let spec = spec("builtin", &[]);
        let default = build_tokenizer(&spec).expect("the builtin tokenizer loads offline");
        assert!(
            build_model_tokenizers(&spec, &default)
                .expect("no per-model names to load")
                .is_empty()
        );
    }

    /// A model that resolves to the run default needs no override entry: the
    /// default is already the fallback, so a single-model run stays on the
    /// allocation-free path.
    #[test]
    fn models_resolving_to_the_default_are_dropped() {
        let spec = spec("builtin", &[("model-a", "builtin"), ("model-b", "builtin")]);
        let default = build_tokenizer(&spec).expect("the builtin tokenizer loads offline");
        assert!(
            build_model_tokenizers(&spec, &default)
                .expect("both names are the default")
                .is_empty()
        );
    }

    /// Each model with a distinct tokenizer gets its own entry, and a name
    /// shared by several models is loaded once.
    #[test]
    fn distinct_per_model_names_build_one_tokenizer_each() {
        let spec = spec(
            "builtin",
            &[
                ("model-a", "cl100k_base"),
                ("model-b", "cl100k_base"),
                ("model-c", "builtin"),
            ],
        );
        let default = build_tokenizer(&spec).expect("the builtin tokenizer loads offline");
        let by_model = build_model_tokenizers(&spec, &default).expect("cl100k_base loads offline");
        assert_eq!(
            by_model.keys().map(String::as_str).collect::<Vec<_>>(),
            vec!["model-a", "model-b"],
            "only the models with a distinct tokenizer keep an override"
        );
        assert_eq!(by_model["model-a"].name(), "cl100k_base");
        assert_eq!(by_model["model-b"].name(), "cl100k_base");
        assert!(
            Arc::ptr_eq(&by_model["model-a"], &by_model["model-b"]),
            "one load is shared by every model naming the same tokenizer"
        );
        assert!(!by_model.contains_key("model-c"));
    }

    /// The accounting resolves a dispatch's wire model to its own tokenizer
    /// and leaves unlisted models on the default.
    #[test]
    fn accounting_resolves_each_wire_model() {
        let spec = spec("builtin", &[("model-a", "cl100k_base")]);
        let default = build_tokenizer(&spec).expect("the builtin tokenizer loads offline");
        let by_model = build_model_tokenizers(&spec, &default).expect("cl100k_base loads offline");
        let model_a = by_model["model-a"].clone();
        let accounting = record_model_token_accounting(default.clone(), by_model, false);
        // `model-a` is listed, so it resolves to its own encoding; `model-b` is
        // unlisted, so it must fall back to the run default. Asserting the
        // resolved tokenizer identity proves the routing directly. Comparing
        // token counts would only prove it when the two encodings happen to
        // tokenize the chosen text differently, which they need not do.
        assert_eq!(
            accounting.for_model("model-a").tokenizer().name(),
            "cl100k_base",
            "a listed wire model resolves to its own encoding"
        );
        assert_eq!(
            accounting.for_model("model-b").tokenizer().name(),
            default.name(),
            "an unlisted wire model keeps the run default encoding"
        );
        assert!(
            Arc::ptr_eq(accounting.for_model("model-a").tokenizer(), &model_a),
            "model-a uses the per-model tokenizer built for it"
        );
        assert!(
            Arc::ptr_eq(accounting.for_model("model-b").tokenizer(), &default),
            "model-b falls back to the run default allocation"
        );
    }
}

#[cfg(test)]
mod adaptive_user_centric_tests {
    use std::{cell::RefCell, path::Path, rc::Rc};

    use aiperf_core::protocol::protocol_dto::PhaseSpec;
    use aiperf_workloads::adaptive::SlotPool;
    use aiperf_workloads::scheduled_phase::adaptive::{
        AdaptiveRuntimeExtension, adaptive_runtime_extension,
    };
    use anyhow::Result;

    fn user_centric_phase(variable: &str, minimum: u32, maximum: u32) -> PhaseSpec {
        serde_json::from_value(serde_json::json!({
            "type": "user_centric", "name": "profiling", "duration": 5.0,
            "exclude_from_results": false, "rate": 5.0, "users": 4, "concurrency": 8,
            "adaptive_scale": {
                "control_variable": variable, "minimum": minimum, "maximum": maximum,
                "assessment_period_seconds": 1.0, "sustain_duration_seconds": 1.0,
                "min_completed_requests": 1, "strategy_type": "ramp_until_fail",
                "step_policy": "sla_margin", "base_step": 1, "max_step_multiplier": 1,
                "step_percent": 0.0,
                "sla_filters": [
                    {"metric_tag": "request_latency", "stat": "p95", "op": "le",
                     "threshold": 100.0}
                ]
            }
        }))
        .expect("a user_centric adaptive phase decodes")
    }

    fn extend(
        phase: &PhaseSpec,
        session_slots: Option<Rc<SlotPool>>,
    ) -> Result<Option<Rc<AdaptiveRuntimeExtension>>> {
        adaptive_runtime_extension(
            phase,
            "proof",
            Path::new("/unused"),
            Some(0),
            Some(0),
            None,
            Rc::new(RefCell::new(Box::new(
                aiperf_workloads::adaptive::intervals::Constant::new(1.0)
                    .expect("a positive constant interval"),
            ))),
            session_slots,
            None,
            None,
            None,
            None,
        )
    }

    /// Accepted native divergence (b), pinned from the runtime side: the local
    /// runtime admits `concurrency` control on a `user_centric` phase (its slot
    /// pool is the session pool; static admission pins the same acceptance in
    /// `adaptive_scale_concurrency_on_user_centric_is_admitted`), while the
    /// distributed issuer refuses every non-`users` control there.
    #[test]
    fn local_runtime_admits_concurrency_control_on_a_user_centric_phase() {
        let extension = extend(
            &user_centric_phase("concurrency", 1, 8),
            Some(Rc::new(SlotPool::new(8))),
        )
        .expect("the local runtime admits adaptive concurrency on user_centric");
        assert!(extension.is_some());
    }

    /// Accepted native divergence (b): the oracle's `UserCentricPhase` inherits
    /// a rate-bearing phase and accepts `request_rate` control, but the native
    /// runtime has no arrival process to retarget on a user_centric phase and
    /// refuses it at execution with a named reason. Static admission
    /// deliberately stays permissive (`adaptive_scale_request_rate_on_user_centric_is_deferred`)
    /// until the parity gap is resolved, so this runtime refusal is the pinned
    /// authority and must not silently become an accepted no-op controller.
    #[test]
    fn local_runtime_refuses_request_rate_control_on_a_user_centric_phase() {
        let error = extend(
            &user_centric_phase("request_rate", 1, 8),
            Some(Rc::new(SlotPool::new(8))),
        )
        .err()
        .expect("request_rate control has no actuator on a user_centric phase");
        assert!(
            error
                .to_string()
                .contains("requires a rate-controlled phase"),
            "{error:#}"
        );
    }

    /// Resource validation stays native-strict: adaptive `concurrency` without
    /// a real session admission pool is refused rather than claiming a
    /// controller with nothing to control (the oracle can claim adaptive
    /// concurrency without a real cap).
    #[test]
    fn local_runtime_refuses_adaptive_concurrency_without_a_session_admission_pool() {
        let error = extend(&user_centric_phase("concurrency", 1, 8), None)
            .err()
            .expect("adaptive concurrency needs session admission");
        assert!(
            error.to_string().contains("requires session admission"),
            "{error:#}"
        );
    }
}
