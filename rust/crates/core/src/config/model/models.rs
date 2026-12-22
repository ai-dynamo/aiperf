// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Typed model-selection policy.

use serde::{Deserialize, Serialize};

/// Model-selection strategy across multiple models.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelStrategy {
    /// Rotate through models in order.
    #[default]
    RoundRobin,
    /// Pick uniformly at random.
    Random,
    /// Weighted random by item `weight`.
    Weighted,
}

/// Per-model tokenizer override (the oracle's `TokenizerOverride`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TokenizerOverride {
    /// HuggingFace tokenizer identifier or local filesystem path.
    pub name: String,
}

/// One selectable model.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelItem {
    /// Model name as sent to the server.
    pub name: String,
    /// Selection weight (only projected when set, for `weighted`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight: Option<f64>,
    /// LoRA adapter name to load with this model (the oracle's
    /// `ModelItem.lora`; declarative — the server must support dynamic
    /// LoRA adapter loading).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lora: Option<String>,
    /// Declared input modalities (the oracle's `ModelItem.modalities`;
    /// a declarative no-op on both engines — no selection strategy
    /// consumes it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modalities: Option<Vec<String>>,
    /// Per-model tokenizer override (the oracle's `ModelItem.tokenizer`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer: Option<TokenizerOverride>,
}

/// The typed `models` section.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Models {
    /// Resolved selection strategy (the materializer applies the
    /// `round_robin` default shared with the protocol-v2 `ModelsSpec`;
    /// the wire member itself is required and never defaults at decode).
    pub strategy: ModelStrategy,
    /// Ordered model items.
    pub items: Vec<ModelItem>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strategy_wire_spellings() {
        assert_eq!(
            serde_json::to_value(ModelStrategy::RoundRobin).unwrap(),
            serde_json::json!("round_robin")
        );
    }

    #[test]
    fn weight_omitted_when_absent() {
        let m = ModelItem {
            name: "x".into(),
            weight: None,
            ..Default::default()
        };
        let v = serde_json::to_value(&m).unwrap();
        assert_eq!(v.get("weight"), None);
    }

    /// The oracle's `ModelItem` declares per-model
    /// `lora`/`modalities`/`tokenizer` members; the wire carries them so a
    /// CR-authored item never fails decode after admission preserved it.
    #[test]
    fn per_model_lora_modalities_tokenizer_decode_and_round_trip() {
        let item: ModelItem = serde_json::from_value(serde_json::json!({
            "name": "base-model",
            "weight": 0.5,
            "lora": "adapter-7",
            "modalities": ["text", "image"],
            "tokenizer": {"name": "hf/other-tokenizer"},
        }))
        .expect("a per-model lora/modalities/tokenizer item must decode");
        assert_eq!(item.lora.as_deref(), Some("adapter-7"));
        assert_eq!(
            item.modalities.as_deref(),
            Some(&["text".to_owned(), "image".to_owned()][..])
        );
        assert_eq!(
            item.tokenizer.as_ref().map(|t| t.name.as_str()),
            Some("hf/other-tokenizer")
        );
        let value = serde_json::to_value(&item).unwrap();
        assert_eq!(value["lora"], serde_json::json!("adapter-7"));
        assert_eq!(
            value["tokenizer"]["name"],
            serde_json::json!("hf/other-tokenizer")
        );

        // Unknown members still fail closed.
        let error = serde_json::from_value::<ModelItem>(serde_json::json!({
            "name": "m",
            "bogus": 1,
        }))
        .expect_err("unknown members fail closed");
        assert!(error.to_string().contains("bogus"), "{error}");
    }

    #[test]
    fn strategy_is_required_on_the_wire() {
        // The wire DTO is strict: a `models` section without `strategy`
        // fails closed at decode. The authored-side `round_robin` default
        // lives in the Config-v2 materializer (`ConfigModelsAdvanced`), not
        // on the protocol-v2 wire shape.
        let error = serde_json::from_value::<Models>(
            serde_json::json!({"items": [{"name": "a"}, {"name": "b"}]}),
        )
        .expect_err("a models section without strategy must not decode");
        assert!(error.to_string().contains("strategy"), "{error}");
    }
}
