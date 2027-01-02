// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Agentic Code synthesis configuration.
//!
//! Defaults and `mu`/`sigma` derivation are part of the seeded sampling
//! contract. Unknown JSON keys are ignored, but the model bounds and
//! cross-field rules the Python oracle enforces on load are applied here too,
//! and a JSON Schema reference document is refused rather than run as defaults.
//! Top-level keys accept the oracle's camelCase alias as well as snake_case,
//! with the alias winning when both are authored.
//! A `--config` value resolves a bundled config name before a file path, as the
//! oracle's `load_config` does.

use std::path::{Path, PathBuf};

use serde::Serialize;
use serde_json::Value;

/// The published JSON Schema `$id` for the Agentic Code generator config.
///
/// Mirrors `CONFIG_SCHEMA_ID` in the Python oracle; a document carrying
/// it is the schema reference, not a loadable config.
const CONFIG_SCHEMA_ID: &str =
    "https://ai-dynamo.github.io/aiperf/schemas/agentic-code-gen-config.json";

/// Largest generator config file accepted.
///
/// A config, or a manifest wrapping `generation_params`, is a small JSON
/// document; reading a multi-gigabyte `--config` path into memory before
/// parsing would be an unbounded read at a path boundary.
const MAX_CONFIG_BYTES: u64 = 8 * 1024 * 1024;

/// Read a `--config` file with a bounded size and a regular-file check.
///
/// The path is the operator's own CLI argument, but the repository's
/// bounded-read rule still applies. `metadata` is taken from the opened
/// handle, so a path swapped between the caller's `is_file` check and this
/// read cannot become a FIFO or device after the check.
fn read_config_file(path: &Path) -> anyhow::Result<Vec<u8>> {
    use std::io::Read;

    let file = std::fs::File::open(path)
        .map_err(|error| anyhow::anyhow!("failed to read {}: {error}", path.display()))?;
    let metadata = file
        .metadata()
        .map_err(|error| anyhow::anyhow!("failed to read {}: {error}", path.display()))?;
    if !metadata.is_file() {
        anyhow::bail!("config path {} is not a regular file", path.display());
    }
    if metadata.len() > MAX_CONFIG_BYTES {
        anyhow::bail!(
            "config {} is {} bytes, larger than the {MAX_CONFIG_BYTES}-byte limit",
            path.display(),
            metadata.len()
        );
    }
    let mut bytes = Vec::new();
    file.take(MAX_CONFIG_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| anyhow::anyhow!("failed to read {}: {error}", path.display()))?;
    if bytes.len() as u64 > MAX_CONFIG_BYTES {
        anyhow::bail!(
            "config {} grew past the {MAX_CONFIG_BYTES}-byte limit while being read",
            path.display()
        );
    }
    Ok(bytes)
}

/// Coerce a JSON value to `f64` the way Pydantic's lax mode does on load: a
/// JSON number, or a numeric string (`str` -> `float` coercion is enabled by
/// default). Anything else — `null`, a bool, a non-numeric string — yields
/// `None`, so the caller can fail closed instead of silently keeping a default.
///
/// This is deliberately narrower than Pydantic, not parity: a JSON bool
/// (`true` -> `1.0`) and an underscore-separated literal (`"1_000"`) are both
/// accepted upstream but yield `None` here. Those divergences are disclosed
/// classes; do not "fix" this comment by widening the
/// coercion, which would silently close a disclosed class.
fn lax_f64(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse::<f64>().ok(),
        _ => None,
    }
}

/// Integer counterpart of [`lax_f64`], matching Pydantic's lax `int` coercion:
/// an integral JSON number or a numeric string. A fractional number, `null` or
/// a non-numeric string yields `None`.
///
/// Deliberately narrower than Pydantic on the same recorded divergences as
/// [`lax_f64`]: a JSON bool and an underscore-separated literal are accepted
/// upstream but yield `None` here, and so does a float string (`"10.0"`),
/// which Pydantic reads as `10`.
fn lax_i64(v: &Value) -> Option<i64> {
    match v {
        Value::Number(n) => n.as_i64().or_else(|| {
            let f = n.as_f64()?;
            (f.fract() == 0.0
                && (-9_223_372_036_854_775_808.0..9_223_372_036_854_775_808.0).contains(&f))
            .then_some(f as i64)
        }),
        Value::String(s) => s.trim().parse::<i64>().ok(),
        _ => None,
    }
}

/// Reject a JSON Schema reference document passed as a config.
///
/// The oracle refuses the published schema in three places: by bundled name,
/// by resolved path, and by content —
/// `$id` equal to `CONFIG_SCHEMA_ID` with a `properties` key present.
/// Only the content rule survives an arbitrary `--config`
/// path, and it is matched exactly here: a document carrying a bare `$schema`
/// (any value) but no matching `$id` is accepted, as it is upstream. Accepting
/// a real schema document would run the generator entirely on defaults and
/// silently emit a degenerate dataset, so a content match fails closed.
fn reject_schema_document(v: &Value) -> anyhow::Result<()> {
    if v.get("$id").and_then(Value::as_str) == Some(CONFIG_SCHEMA_ID)
        && v.get("properties").is_some()
    {
        anyhow::bail!(
            "config is a JSON Schema reference document, not an Agentic Code generator config; \
             pass a config or manifest JSON instead"
        );
    }
    Ok(())
}

/// Whether the two restart spellings disagree, using the oracle's raw
/// pre-coercion `!=`: two numbers compare numerically
/// (`1 == 1.0`), while any other pair compares by exact JSON value, so a
/// wrong-typed spelling counts as a disagreement instead of being dropped.
fn restart_spellings_differ(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(_), Value::Number(_)) => a.as_f64() != b.as_f64(),
        _ => a != b,
    }
}

/// Require a present field to be a JSON object, matching Pydantic's model
/// validation: a wrong-typed value for a nested model field, or a `null` where
/// the field is not Optional, is an error, not a silent fall-back to that
/// sub-tree's defaults. Without this a
/// `Value::get` on a non-object returns `None` for every sub-field, so the
/// whole default sub-tree loads and the run silently synthesizes a different
/// dataset than authored. The oracle refuses `cache`, `inter_turn_delay` and
/// `cache.layer1_5_groups` for a wrong-typed or `null` value, and `turns` and
/// `reset` for a wrong-typed non-`null` value (their `null` is the Optional
/// `None`). `turns` is carved out of the `null` case at its call site, which
/// tests `is_some_and(|t| !t.is_null())` before reaching this guard.
fn require_object<'a>(v: &'a Value, field: &str) -> anyhow::Result<&'a Value> {
    if v.is_object() {
        Ok(v)
    } else {
        anyhow::bail!("{field} must be an object (got {v})")
    }
}

/// Read a top-level config key under its camelCase alias and its snake_case
/// field name, with the alias winning when both are present.
///
/// `SessionDistributionConfig` inherits `BaseConfig`'s
/// `alias_generator=to_camel, populate_by_name=True` (`config/base.py` lines
/// 21-23), so Pydantic accepts either spelling and
/// resolves the alias first. The nested models inherit `AIPerfBaseModel`, which
/// carries no alias generator, so only these top-level keys have a camelCase
/// spelling; a nested `agenticFraction` is stored as an ignored extra upstream
/// and stays ignored here. The alias is checked first even when its value is
/// `null`, because a present alias is what the oracle validates.
fn aliased<'a>(
    obj: &'a serde_json::Map<String, Value>,
    snake: &str,
    camel: &str,
) -> Option<&'a Value> {
    obj.get(camel).or_else(|| obj.get(snake))
}

/// Coerce a present JSON value to a finite `f64`, naming the owning config path
/// and including the offending value on failure. Shared by the required and
/// optional lognormal leaves so both refuse a non-numeric value the same way.
fn finite_f64(raw: &Value, key: &str, field: &str) -> anyhow::Result<f64> {
    lax_f64(raw)
        .filter(|n| n.is_finite())
        .ok_or_else(|| anyhow::anyhow!("{field}.{key} must be a finite number (got {raw})"))
}

/// Required numeric leaf of a lognormal params object.
///
/// Coerces the way Pydantic's lax `float` field does on load — a JSON number or
/// a numeric string — so an authored `"1000"` is the oracle's `1000.0` rather
/// than a refusal that claims the field is missing. A non-finite value is
/// refused here because a `NaN` would otherwise satisfy every ordering bound
/// (`NaN` compares false) and reach the sampler. `field` names the owning config
/// path for the error.
fn require_number(v: &Value, key: &str, field: &str) -> anyhow::Result<f64> {
    match v.get(key) {
        None => anyhow::bail!("{field}.{key} is required"),
        Some(raw) => finite_f64(raw, key, field),
    }
}

/// Optional numeric leaf of a lognormal params object (`mu`/`sigma`).
///
/// An absent key or an explicit `null` is `None`, matching the oracle's
/// `float | None` default, so a lone `mu`/`sigma` still reaches the pairing
/// check. A present non-`null` value is coerced and finite-checked exactly as
/// [`require_number`] does, so a quoted `"6.8"` is the oracle's `6.8` while a
/// genuinely non-numeric value is refused with a field-path-named message
/// rather than silently treated as absent (which would misreport a supplied
/// field as missing).
fn optional_number(v: &Value, key: &str, field: &str) -> anyhow::Result<Option<f64>> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(raw) => finite_f64(raw, key, field).map(Some),
    }
}

/// Required integer leaf of the `turns` object.
///
/// Coerces the way Pydantic's lax `int` field does on load — an integral JSON
/// number or a numeric string — so an authored `"10"` is the oracle's `10`
/// instead of a silent `0` that `validate` then reports as a value the user
/// never wrote. `key` is the short field name; the error names `turns.<key>`.
fn require_turns_int(t: &Value, key: &str) -> anyhow::Result<i64> {
    match t.get(key) {
        None => anyhow::bail!("turns.{key} is required"),
        Some(raw) => lax_i64(raw)
            .ok_or_else(|| anyhow::anyhow!("turns.{key} must be an integer (got {raw})")),
    }
}

/// Lognormal parameters with real-space summary statistics.
///
/// `mu`/`sigma` are resolved from `mean`/`median` unless both are authored:
/// `mu = ln(median)`, `sigma = sqrt(2 * ln(mean/median))` if `mean/median > 1`
/// else `0`.
#[derive(Clone, Debug, Serialize)]
pub struct LognormalParams {
    pub mu: f64,
    pub sigma: f64,
    pub mean: f64,
    pub median: f64,
    pub min: Option<f64>,
    pub max: Option<f64>,
}

impl LognormalParams {
    /// Construct from real-space `mean` and `median`.
    pub fn from_mean_median(mean: f64, median: f64) -> Self {
        Self::new(mean, median, None, None, None, None)
    }

    /// Honor an authored `mu`/`sigma` pair; otherwise derive both from `mean`
    /// and `median`. A lone `mu` or `sigma` is discarded, since the pair is
    /// resolved together.
    pub fn new(
        mean: f64,
        median: f64,
        mu: Option<f64>,
        sigma: Option<f64>,
        min: Option<f64>,
        max: Option<f64>,
    ) -> Self {
        let (mu, sigma) = match (mu, sigma) {
            (Some(mu), Some(sigma)) => (mu, sigma),
            _ => {
                let mu = median.ln();
                let ratio = mean / median;
                let sigma = if ratio > 1.0 {
                    (2.0 * ratio.ln()).sqrt()
                } else {
                    0.0
                };
                (mu, sigma)
            }
        };
        Self {
            mu,
            sigma,
            mean,
            median,
            min,
            max,
        }
    }

    /// Parse from a JSON object, honoring an explicit `mu`/`sigma` pair.
    /// `field` names the owning config path for the error.
    fn from_json(v: &Value, field: &str) -> anyhow::Result<Self> {
        let mean = require_number(v, "mean", field)?;
        let median = require_number(v, "median", field)?;
        let mu = optional_number(v, "mu", field)?;
        let sigma = optional_number(v, "sigma", field)?;
        if mu.is_some() != sigma.is_some() {
            anyhow::bail!("mu and sigma must be supplied as a pair");
        }
        let min = v.get("min").and_then(Value::as_f64);
        let max = v.get("max").and_then(Value::as_f64);
        Ok(Self::new(mean, median, mu, sigma, min, max))
    }

    /// Enforce the bounds Python's `LognormalParams` model applies on load.
    /// `field` names the owning config path for the error.
    fn validate(&self, field: &str) -> anyhow::Result<()> {
        if self.mean <= 0.0 {
            anyhow::bail!("{field}.mean must be > 0 (got {})", self.mean);
        }
        if self.median <= 0.0 {
            anyhow::bail!("{field}.median must be > 0 (got {})", self.median);
        }
        if self.mean < self.median {
            anyhow::bail!(
                "{field}: mean ({}) must be >= median ({}) for lognormal",
                self.mean,
                self.median
            );
        }
        if let Some(min) = self.min
            && min <= 0.0
        {
            anyhow::bail!("{field}.min must be > 0 (got {min})");
        }
        if let Some(max) = self.max
            && max <= 0.0
        {
            anyhow::bail!("{field}.max must be > 0 (got {max})");
        }
        if let (Some(min), Some(max)) = (self.min, self.max)
            && min > max
        {
            anyhow::bail!("{field}: min ({min}) must be <= max ({max})");
        }
        if self.sigma < 0.0 {
            anyhow::bail!("{field}.sigma must be >= 0 (got {})", self.sigma);
        }
        if !self.mu.is_finite() {
            anyhow::bail!("{field}.mu must be finite");
        }
        if !self.sigma.is_finite() {
            anyhow::bail!("{field}.sigma must be finite");
        }
        Ok(())
    }
}

/// Lognormal config for new tokens per turn with truncation-bias correction.
#[derive(Clone, Debug, Serialize)]
pub struct NewTokensPerTurnConfig {
    #[serde(flatten)]
    pub params: LognormalParams,
    pub bias: f64,
}

impl NewTokensPerTurnConfig {
    /// `bias > 0` and the inherited lognormal bounds.
    fn validate(&self) -> anyhow::Result<()> {
        self.params.validate("new_tokens_per_turn")?;
        if self.bias <= 0.0 {
            anyhow::bail!("new_tokens_per_turn.bias must be > 0 (got {})", self.bias);
        }
        Ok(())
    }
}

/// Two-component mixture model for inter-turn delays.
#[derive(Clone, Debug, Serialize)]
pub struct MixtureDelayConfig {
    pub agentic_fraction: f64,
    pub agentic_delay: LognormalParams,
    pub human_delay: LognormalParams,
    pub max: Option<f64>,
}

impl MixtureDelayConfig {
    /// `agentic_fraction` in `[0, 1]`, `max >= 0`, and component bounds.
    fn validate(&self) -> anyhow::Result<()> {
        if !(0.0..=1.0).contains(&self.agentic_fraction) {
            anyhow::bail!(
                "inter_turn_delay.agentic_fraction must be within [0, 1] (got {})",
                self.agentic_fraction
            );
        }
        self.agentic_delay
            .validate("inter_turn_delay.agentic_delay")?;
        self.human_delay.validate("inter_turn_delay.human_delay")?;
        if let Some(max) = self.max
            && max < 0.0
        {
            anyhow::bail!("inter_turn_delay.max must be >= 0 (got {max})");
        }
        Ok(())
    }
}

/// Context-dependent reset probability config.
#[derive(Clone, Debug, Serialize)]
pub struct ResetConfig {
    pub base_probability: f64,
    pub context_scaling: f64,
}

impl ResetConfig {
    /// `base_probability` in `[0, 1]` and `context_scaling >= 1`.
    fn validate(&self) -> anyhow::Result<()> {
        if !(0.0..=1.0).contains(&self.base_probability) {
            anyhow::bail!(
                "reset.base_probability must be within [0, 1] (got {})",
                self.base_probability
            );
        }
        if self.context_scaling < 1.0 {
            anyhow::bail!(
                "reset.context_scaling must be >= 1 (got {})",
                self.context_scaling
            );
        }
        Ok(())
    }
}

/// Group assignment for L1.5 cache sharing via a Zipf distribution.
#[derive(Clone, Debug, Serialize)]
pub struct Layer15GroupConfig {
    pub num_groups: i64,
    pub zipf_alpha: f64,
}

impl Layer15GroupConfig {
    /// `num_groups >= 1` and `zipf_alpha >= 0`.
    fn validate(&self) -> anyhow::Result<()> {
        if self.num_groups < 1 {
            anyhow::bail!(
                "cache.layer1_5_groups.num_groups must be >= 1 (got {})",
                self.num_groups
            );
        }
        if self.zipf_alpha < 0.0 {
            anyhow::bail!(
                "cache.layer1_5_groups.zipf_alpha must be >= 0 (got {})",
                self.zipf_alpha
            );
        }
        Ok(())
    }
}

/// Token sizes for the KV cache prefix model.
#[derive(Clone, Debug, Serialize)]
pub struct CacheLayerConfig {
    pub layer1_tokens: i64,
    pub layer1_5_tokens: i64,
    pub layer2: LognormalParams,
    pub layer1_5_groups: Layer15GroupConfig,
}

impl CacheLayerConfig {
    /// Non-negative layer sizes plus the nested bounds.
    fn validate(&self) -> anyhow::Result<()> {
        if self.layer1_tokens < 0 {
            anyhow::bail!(
                "cache.layer1_tokens must be >= 0 (got {})",
                self.layer1_tokens
            );
        }
        if self.layer1_5_tokens < 0 {
            anyhow::bail!(
                "cache.layer1_5_tokens must be >= 0 (got {})",
                self.layer1_5_tokens
            );
        }
        self.layer2.validate("cache.layer2")?;
        self.layer1_5_groups.validate()?;
        Ok(())
    }
}

/// Explicit target distribution for turns per session.
#[derive(Clone, Debug, Serialize)]
pub struct TurnCountConfig {
    pub mean: i64,
    pub median: i64,
    pub min: i64,
    pub max: i64,
    pub allow_truncation: bool,
    pub max_session_attempts: Option<i64>,
}

impl TurnCountConfig {
    /// Return bounded lognormal parameters for integer turn sampling.
    pub fn to_lognormal(&self) -> LognormalParams {
        LognormalParams::new(
            self.mean as f64,
            self.median as f64,
            None,
            None,
            Some(self.min as f64),
            Some(self.max as f64),
        )
    }

    /// Positive bounds, ordering, and the truncation/attempts exclusivity
    /// Python's model enforces.
    fn validate(&self) -> anyhow::Result<()> {
        if self.mean <= 0 {
            anyhow::bail!("turns.mean must be > 0 (got {})", self.mean);
        }
        if self.median <= 0 {
            anyhow::bail!("turns.median must be > 0 (got {})", self.median);
        }
        if self.min <= 0 {
            anyhow::bail!("turns.min must be > 0 (got {})", self.min);
        }
        if self.max <= 0 {
            anyhow::bail!("turns.max must be > 0 (got {})", self.max);
        }
        if self.mean < self.median {
            anyhow::bail!(
                "turns: mean ({}) must be >= median ({}) for lognormal",
                self.mean,
                self.median
            );
        }
        if self.min > self.median {
            anyhow::bail!(
                "turns: min ({}) must be <= median ({})",
                self.min,
                self.median
            );
        }
        if self.mean > self.max {
            anyhow::bail!("turns: mean ({}) must be <= max ({})", self.mean, self.max);
        }
        if self.min > self.max {
            anyhow::bail!("turns: min ({}) must be <= max ({})", self.min, self.max);
        }
        if let Some(attempts) = self.max_session_attempts
            && attempts < 1
        {
            anyhow::bail!("turns.max_session_attempts must be >= 1 (got {attempts})");
        }
        if self.allow_truncation && self.max_session_attempts.is_some() {
            anyhow::bail!(
                "turns: max_session_attempts cannot be set when allow_truncation is true"
            );
        }
        if !self.allow_truncation && self.max_session_attempts.is_none() {
            anyhow::bail!("turns.max_session_attempts must be set when allow_truncation is false");
        }
        Ok(())
    }
}

/// Configuration for synthesizing Agentic Code sessions.
#[derive(Clone, Debug, Serialize)]
pub struct SessionDistributionConfig {
    pub new_tokens_per_turn: NewTokensPerTurnConfig,
    pub generation_length: LognormalParams,
    pub inter_turn_delay: MixtureDelayConfig,
    pub reset: Option<ResetConfig>,
    pub turns: Option<TurnCountConfig>,
    pub max_prompt_tokens: i64,
    pub block_size: i64,
    pub cache: CacheLayerConfig,
    pub restart_initial_probability: f64,
    pub restart_turn_range: [i64; 2],
}

impl Default for SessionDistributionConfig {
    fn default() -> Self {
        Self {
            new_tokens_per_turn: NewTokensPerTurnConfig {
                params: LognormalParams::from_mean_median(3500.0, 1800.0),
                bias: 1.0,
            },
            generation_length: LognormalParams::from_mean_median(500.0, 300.0),
            inter_turn_delay: MixtureDelayConfig {
                agentic_fraction: 0.7,
                agentic_delay: LognormalParams::from_mean_median(2500.0, 1800.0),
                human_delay: LognormalParams::from_mean_median(40000.0, 25000.0),
                max: None,
            },
            reset: Some(ResetConfig {
                base_probability: 0.02,
                context_scaling: 2.0,
            }),
            turns: None,
            max_prompt_tokens: 200_000,
            block_size: 512,
            cache: CacheLayerConfig {
                layer1_tokens: 32_000,
                layer1_5_tokens: 20_000,
                layer2: LognormalParams::from_mean_median(10_000.0, 5_000.0),
                layer1_5_groups: Layer15GroupConfig {
                    num_groups: 50,
                    zipf_alpha: 1.2,
                },
            },
            restart_initial_probability: 0.0,
            restart_turn_range: [5, 15],
        }
    }
}

/// The bundled Agentic Code generator configs, vendored byte-identical from the
/// oracle's Agentic Code configuration bundle at the pinned revision.
///
/// `--config <name>` resolves one of these *before* the path check, exactly as
/// the oracle's `load_config` does (`config.py`), so a bundled name
/// shadows a same-named file in the working directory. The bundled `default`
/// is not the model default: it is a distinct authored config (167k context,
/// 6000/6000 new tokens per turn), which is why omitting `--config` and passing
/// `--config default` synthesize different datasets upstream too.
const BUNDLED_CONFIGS: &[(&str, &str)] = &[("default", include_str!("configs/default.json"))];

/// The bundled config that is a JSON Schema reference rather than a loadable
/// config. The oracle refuses it by name before the path check, so `--config
/// spec` is an error and not a load.
const SPEC_CONFIG_NAME: &str = "spec";

/// Names of the bundled configs `--config` resolves, sorted, excluding the
/// schema reference — the oracle's `list_bundled_configs`.
///
/// The sort and the exclusion are done here rather than assumed of
/// [`BUNDLED_CONFIGS`], so the not-found message keeps the oracle's shape when
/// another bundled config is added.
fn list_bundled_configs() -> Vec<&'static str> {
    let mut names: Vec<&'static str> = BUNDLED_CONFIGS
        .iter()
        .map(|(name, _)| *name)
        .filter(|name| *name != SPEC_CONFIG_NAME)
        .collect();
    names.sort_unstable();
    names
}

/// The embedded body of a bundled config, or `None` when `name` is not one.
fn bundled_config(name: &str) -> Option<&'static str> {
    BUNDLED_CONFIGS
        .iter()
        .find(|(bundled, _)| *bundled == name)
        .map(|(_, body)| *body)
}

/// Where a `--config` value resolves to.
enum ConfigSource {
    /// The embedded body of the bundled config the value names.
    Bundled(&'static str),
    /// A filesystem path to read.
    File(PathBuf),
}

/// Resolve a `--config` value the way the oracle's `load_config` does: a
/// bundled name wins over a same-named file, then an existing file path
/// (`config.py`).
///
/// `is_file` is injected so the precedence is testable without changing the
/// process working directory, which a parallel test harness shares.
fn resolve_source(path_or_name: &str, is_file: impl Fn(&Path) -> bool) -> Option<ConfigSource> {
    if let Some(body) = bundled_config(path_or_name) {
        return Some(ConfigSource::Bundled(body));
    }
    let p = Path::new(path_or_name);
    is_file(p).then(|| ConfigSource::File(p.to_path_buf()))
}

impl SessionDistributionConfig {
    /// Load a bundled config name, raw config JSON, or a manifest containing
    /// `generation_params`.
    ///
    /// Resolution order matches the oracle's `load_config` (`config.py`):
    /// a bundled name wins over a same-named file, then an existing file path,
    /// then a not-found error that lists the bundled names. `spec` is refused as
    /// the schema reference it is, as upstream.
    pub fn load(path_or_name: &str) -> anyhow::Result<Self> {
        if path_or_name == SPEC_CONFIG_NAME {
            anyhow::bail!("spec.json is a JSON Schema reference, not a loadable config");
        }
        match resolve_source(path_or_name, Path::is_file) {
            Some(ConfigSource::Bundled(body)) => {
                Self::from_json_bytes(body.as_bytes(), path_or_name)
            }
            Some(ConfigSource::File(p)) => {
                let bytes = read_config_file(&p)?;
                Self::from_json_bytes(&bytes, &p.display().to_string())
            }
            None => anyhow::bail!(
                "Config '{path_or_name}' not found. Bundled configs: [{}]. Or provide a file path.",
                list_bundled_configs()
                    .iter()
                    .map(|name| format!("'{name}'"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        }
    }

    /// Parse config bytes, unwrapping a manifest's `generation_params`.
    /// `source` names the config in the error, as the oracle names the path.
    fn from_json_bytes(bytes: &[u8], source: &str) -> anyhow::Result<Self> {
        let mut data: Value = serde_json::from_slice(bytes)
            .map_err(|e| anyhow::anyhow!("config {source} is not valid JSON: {e}"))?;
        reject_schema_document(&data)?;
        if let Some(inner) = data.get("generation_params") {
            data = inner.clone();
        }
        Self::from_value(&data)
    }

    /// Build from JSON, applying defaults and supported aliases.
    ///
    /// The schema-document refusal runs here as well as in `load`, so a schema
    /// nested under `generation_params` is also refused — stricter than the
    /// oracle's pre-unwrap-only check, and safe because
    /// such a document is never a loadable config.
    pub fn from_value(v: &Value) -> anyhow::Result<Self> {
        let obj = v
            .as_object()
            .ok_or_else(|| anyhow::anyhow!("config must be a JSON object"))?;
        reject_schema_document(v)?;
        let mut cfg = Self::default();

        if let Some(ntp) = aliased(obj, "new_tokens_per_turn", "newTokensPerTurn") {
            let params = LognormalParams::from_json(ntp, "new_tokens_per_turn")?;
            let bias = ntp.get("bias").and_then(Value::as_f64).unwrap_or(1.0);
            cfg.new_tokens_per_turn = NewTokensPerTurnConfig { params, bias };
        }
        if let Some(gl) = aliased(obj, "generation_length", "generationLength") {
            cfg.generation_length = LognormalParams::from_json(gl, "generation_length")?;
        }
        if let Some(itd) = aliased(obj, "inter_turn_delay", "interTurnDelay") {
            let itd = require_object(itd, "inter_turn_delay")?;
            cfg.inter_turn_delay = MixtureDelayConfig {
                agentic_fraction: itd
                    .get("agentic_fraction")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.7),
                agentic_delay: match itd.get("agentic_delay") {
                    Some(a) => LognormalParams::from_json(a, "inter_turn_delay.agentic_delay")?,
                    None => LognormalParams::from_mean_median(2500.0, 1800.0),
                },
                human_delay: match itd.get("human_delay") {
                    Some(h) => LognormalParams::from_json(h, "inter_turn_delay.human_delay")?,
                    None => LognormalParams::from_mean_median(40000.0, 25000.0),
                },
                max: itd.get("max").and_then(Value::as_f64),
            };
        }
        // Explicit turn targets disable probabilistic reset unless reset is authored.
        let turns_present = obj.get("turns").is_some_and(|t| !t.is_null());
        if let Some(r) = obj.get("reset") {
            cfg.reset = if r.is_null() {
                // `reset` is Optional upstream, so an explicit `null` is `None`.
                None
            } else {
                let r = require_object(r, "reset")?;
                Some(ResetConfig {
                    base_probability: r
                        .get("base_probability")
                        .and_then(Value::as_f64)
                        .unwrap_or(0.02),
                    context_scaling: r
                        .get("context_scaling")
                        .and_then(Value::as_f64)
                        .unwrap_or(2.0),
                })
            };
        } else if turns_present {
            cfg.reset = None;
        }
        if turns_present {
            let t = require_object(&obj["turns"], "turns")?;
            let allow_truncation = t
                .get("allow_truncation")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let max_session_attempts = t.get("max_session_attempts").and_then(Value::as_i64);
            cfg.turns = Some(TurnCountConfig {
                mean: require_turns_int(t, "mean")?,
                median: require_turns_int(t, "median")?,
                min: require_turns_int(t, "min")?,
                max: require_turns_int(t, "max")?,
                allow_truncation,
                // Preserve an authored value under `allow_truncation` so
                // `validate` can reject it, matching the oracle;
                // only a non-truncating config gets the
                // 100 default.
                max_session_attempts: if allow_truncation {
                    max_session_attempts
                } else {
                    Some(max_session_attempts.unwrap_or(100))
                },
            });
        }
        if let Some(raw) = aliased(obj, "max_prompt_tokens", "maxPromptTokens") {
            cfg.max_prompt_tokens = lax_i64(raw).ok_or_else(|| {
                anyhow::anyhow!("max_prompt_tokens must be an integer (got {raw})")
            })?;
        }
        if let Some(raw) = aliased(obj, "block_size", "blockSize") {
            cfg.block_size = lax_i64(raw)
                .ok_or_else(|| anyhow::anyhow!("block_size must be an integer (got {raw})"))?;
        }
        if let Some(cache) = obj.get("cache") {
            let cache = require_object(cache, "cache")?;
            let default_cache = CacheLayerConfig {
                layer1_tokens: 32_000,
                layer1_5_tokens: 20_000,
                layer2: LognormalParams::from_mean_median(10_000.0, 5_000.0),
                layer1_5_groups: Layer15GroupConfig {
                    num_groups: 50,
                    zipf_alpha: 1.2,
                },
            };
            cfg.cache = CacheLayerConfig {
                layer1_tokens: cache
                    .get("layer1_tokens")
                    .and_then(Value::as_i64)
                    .unwrap_or(default_cache.layer1_tokens),
                layer1_5_tokens: cache
                    .get("layer1_5_tokens")
                    .and_then(Value::as_i64)
                    .unwrap_or(default_cache.layer1_5_tokens),
                layer2: match cache.get("layer2") {
                    Some(l2) => LognormalParams::from_json(l2, "cache.layer2")?,
                    None => default_cache.layer2,
                },
                layer1_5_groups: match cache.get("layer1_5_groups") {
                    Some(g) => {
                        let g = require_object(g, "cache.layer1_5_groups")?;
                        Layer15GroupConfig {
                            // A wrong-typed value must not silently become the
                            // default; a negative one is rejected by `validate`.
                            num_groups: match g.get("num_groups") {
                                Some(v) => lax_i64(v).ok_or_else(|| {
                                    anyhow::anyhow!(
                                        "cache.layer1_5_groups.num_groups must be an integer (got {v})"
                                    )
                                })?,
                                None => 50,
                            },
                            zipf_alpha: g.get("zipf_alpha").and_then(Value::as_f64).unwrap_or(1.2),
                        }
                    }
                    None => default_cache.layer1_5_groups,
                },
            };
        }
        // The two spellings are one field. The oracle compares the raw JSON
        // values before coercion, lets a present `restart_fraction` (even
        // `null`) win, and treats a `null` `restart_initial_probability` as
        // absent — but only inside its `if "restart_fraction" in data` block.
        // A disagreement — including one spelling being
        // wrong-typed — is an error, not a silent precedence. The
        // `restartInitialProbability` alias is not part of that raw check: the
        // oracle only inspects the snake_case key there, then lets the field
        // alias win, so a camelCase value overrides `restart_fraction` without
        // a disagreement error.
        let restart_fraction = obj.get("restart_fraction");
        let restart_probability = obj.get("restart_initial_probability");
        let restart_probability_alias = obj.get("restartInitialProbability");
        if let (Some(rf), Some(rip)) = (restart_fraction, restart_probability)
            && !rip.is_null()
            && restart_spellings_differ(rf, rip)
        {
            anyhow::bail!("restart_fraction cannot differ from restart_initial_probability");
        }
        // A present `restart_fraction` supplies the value even when the other
        // spelling is `null`, unless the camelCase alias is authored, which the
        // oracle's field resolution prefers. With no `restart_fraction` and no
        // alias, the raw `restart_initial_probability` is what the oracle
        // validates, so a lone `null` reaches the `float` field and is refused
        // rather than silently defaulting to 0.0.
        if let Some(authored) = restart_probability_alias
            .or(restart_fraction)
            .or(restart_probability)
        {
            cfg.restart_initial_probability = lax_f64(authored).ok_or_else(|| {
                anyhow::anyhow!("restart_initial_probability must be a number (got {authored})")
            })?;
        }
        // `restart_turn_range` is a `list[int]` of exactly two elements;
        // a wrong length or element type is an error,
        // not a silent fall-back to the default range.
        if let Some(v) = aliased(obj, "restart_turn_range", "restartTurnRange") {
            let arr = v.as_array().ok_or_else(|| {
                anyhow::anyhow!("restart_turn_range must be a list of two integers (got {v})")
            })?;
            if arr.len() != 2 {
                anyhow::bail!(
                    "restart_turn_range must have exactly 2 elements (got {})",
                    arr.len()
                );
            }
            let lo = lax_i64(&arr[0]).ok_or_else(|| {
                anyhow::anyhow!("restart_turn_range[0] must be an integer (got {})", arr[0])
            })?;
            let hi = lax_i64(&arr[1]).ok_or_else(|| {
                anyhow::anyhow!("restart_turn_range[1] must be an integer (got {})", arr[1])
            })?;
            cfg.restart_turn_range = [lo, hi];
        }
        cfg.validate()?;
        Ok(cfg)
    }

    /// Enforce the bounds and cross-field rules Python's `SessionDistributionConfig`
    /// model applies on every load.
    pub fn validate(&self) -> anyhow::Result<()> {
        self.new_tokens_per_turn.validate()?;
        self.generation_length.validate("generation_length")?;
        self.inter_turn_delay.validate()?;
        if let Some(reset) = &self.reset {
            reset.validate()?;
        }
        if let Some(turns) = &self.turns {
            turns.validate()?;
        }
        if self.max_prompt_tokens < 1 {
            anyhow::bail!(
                "max_prompt_tokens must be >= 1 (got {})",
                self.max_prompt_tokens
            );
        }
        if self.block_size < 1 {
            anyhow::bail!("block_size must be >= 1 (got {})", self.block_size);
        }
        self.cache.validate()?;
        if !(0.0..=1.0).contains(&self.restart_initial_probability) {
            anyhow::bail!(
                "restart_initial_probability must be within [0, 1] (got {})",
                self.restart_initial_probability
            );
        }
        let [lo, hi] = self.restart_turn_range;
        if lo < 1 {
            anyhow::bail!("restart_turn_range minimum must be >= 1");
        }
        if hi <= lo {
            anyhow::bail!("restart_turn_range must be ordered as [min, max)");
        }
        if self.turns.is_some() {
            if self.reset.is_some() {
                anyhow::bail!("turns mode cannot be combined with reset");
            }
            if self.restart_initial_probability != 0.0 {
                anyhow::bail!("turns mode cannot be combined with restart_initial_probability");
            }
            self.validate_turn_feasibility()?;
        }
        Ok(())
    }

    /// Reject clearly impossible explicit-turn configs up front.
    fn validate_turn_feasibility(&self) -> anyhow::Result<()> {
        let Some(turns) = &self.turns else {
            return Ok(());
        };
        let min_l2 = self.cache.layer2.min.map(|v| v as i64).unwrap_or(1);
        let min_new_tokens = self
            .new_tokens_per_turn
            .params
            .min
            .map(|v| v as i64)
            .unwrap_or(1);
        let min_output = match self.generation_length.max {
            Some(gen_max) => 30.min(gen_max as i64),
            None => 30,
        };

        let mut input_length = self
            .cache
            .layer1_tokens
            .saturating_add(self.cache.layer1_5_tokens)
            .saturating_add(min_l2);
        if input_length >= self.max_prompt_tokens {
            anyhow::bail!(
                "turns mode is impossible: minimum initial context exceeds max_prompt_tokens"
            );
        }
        if turns.allow_truncation {
            return Ok(());
        }
        for _ in 1..turns.min {
            input_length = input_length
                .saturating_add(min_output)
                .saturating_add(min_new_tokens);
            if input_length >= self.max_prompt_tokens {
                anyhow::bail!(
                    "turns mode is impossible: minimum turn count cannot fit under max_prompt_tokens"
                );
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The defaults must satisfy the model's own constraints.
    #[test]
    fn default_config_is_valid() {
        SessionDistributionConfig::default()
            .validate()
            .expect("built-in defaults must validate");
    }

    /// `mean < median` must be an error, not a silent
    /// `sigma = 0` that pins every sampled length to the median.
    #[test]
    fn rejects_mean_below_median() {
        let err = SessionDistributionConfig::from_value(&json!({
            "new_tokens_per_turn": {"mean": 1000, "median": 2000}
        }))
        .expect_err("mean < median must be rejected");
        assert!(err.to_string().contains("must be >= median"), "{err}");
    }

    /// A restart probability above 1 must be an error, not
    /// a dataset that exceeds `--num-sessions`.
    #[test]
    fn rejects_restart_probability_above_one() {
        let err = SessionDistributionConfig::from_value(&json!({
            "restart_initial_probability": 5.0
        }))
        .expect_err("restart_initial_probability > 1 must be rejected");
        assert!(
            err.to_string()
                .contains("restart_initial_probability must be within [0, 1]"),
            "{err}"
        );
    }

    /// `min > max` must be an error, not a sampler pinned
    /// to `max`.
    #[test]
    fn rejects_min_above_max() {
        let err = SessionDistributionConfig::from_value(&json!({
            "generation_length": {"mean": 500, "median": 300, "min": 900, "max": 100}
        }))
        .expect_err("min > max must be rejected");
        assert!(err.to_string().contains("must be <= max"), "{err}");
    }

    /// An authored `max_session_attempts` alongside
    /// `allow_truncation` must be an error, not silently discarded.
    #[test]
    fn rejects_authored_max_session_attempts_with_allow_truncation() {
        let err = SessionDistributionConfig::from_value(&json!({
            "turns": {
                "mean": 10, "median": 10, "min": 5, "max": 20,
                "allow_truncation": true,
                "max_session_attempts": 5
            }
        }))
        .expect_err("max_session_attempts with allow_truncation must be rejected");
        assert!(
            err.to_string()
                .contains("max_session_attempts cannot be set when allow_truncation is true"),
            "{err}"
        );
    }

    #[test]
    fn rejects_lone_mu_or_sigma() {
        let err = SessionDistributionConfig::from_value(&json!({
            "new_tokens_per_turn": {"mean": 3500, "median": 1800, "mu": 7.0}
        }))
        .expect_err("a lone mu must be rejected");
        assert!(err.to_string().contains("supplied as a pair"), "{err}");
    }

    #[test]
    fn rejects_nonpositive_bias() {
        let err = SessionDistributionConfig::from_value(&json!({
            "new_tokens_per_turn": {"mean": 3500, "median": 1800, "bias": 0.0}
        }))
        .expect_err("bias <= 0 must be rejected");
        assert!(err.to_string().contains("bias must be > 0"), "{err}");
    }

    /// No lognormal carries a load-time token-range bound. A median
    /// bound cannot cover the sampled tail (the sample is `exp(mu + sigma*z)`),
    /// so an absurd `mu` is accepted here and the *sampled* `output_length` is
    /// refused before anything is written (`synth.rs`). The oracle runs all of
    /// these, so refusing them at load would be a divergence.
    #[test]
    fn accepts_large_mu_for_every_lognormal_at_load() {
        SessionDistributionConfig::from_value(&json!({
            "generation_length": {"mean": 1000, "median": 900, "mu": 68.0, "sigma": 0.1}
        }))
        .expect("generation_length's sampled value is checked, not its config mu");

        SessionDistributionConfig::from_value(&json!({
            "generation_length": {"mean": 1000, "median": 900, "max": 1e30}
        }))
        .expect("a huge max clips the sample; the clipped value is checked");

        SessionDistributionConfig::from_value(&json!({
            "new_tokens_per_turn": {"mean": 3500, "median": 1800, "mu": 68.0, "sigma": 0.1}
        }))
        .expect("new_tokens_per_turn's sample is discarded, so no bound applies");

        SessionDistributionConfig::from_value(&json!({
            "cache": {"layer2": {"mean": 10000, "median": 5000, "mu": 68.0, "sigma": 0.1}}
        }))
        .expect("cache.layer2's sample is clipped, so no bound applies");

        SessionDistributionConfig::from_value(&json!({
            "inter_turn_delay": {
                "agentic_delay": {"mean": 2500, "median": 1800, "mu": 68.0, "sigma": 0.1},
                "human_delay": {"mean": 40000, "median": 25000, "mu": 68.0, "sigma": 0.1}
            }
        }))
        .expect("a delay lognormal's mu is a float in milliseconds, so no bound applies");
    }

    #[test]
    fn rejects_turns_combined_with_reset() {
        let err = SessionDistributionConfig::from_value(&json!({
            "reset": {"base_probability": 0.02, "context_scaling": 2.0},
            "turns": {"mean": 10, "median": 10, "min": 5, "max": 20}
        }))
        .expect_err("turns with reset must be rejected");
        assert!(
            err.to_string()
                .contains("turns mode cannot be combined with reset"),
            "{err}"
        );
    }

    #[test]
    fn rejects_restart_fraction_disagreement() {
        let err = SessionDistributionConfig::from_value(&json!({
            "restart_fraction": 0.1,
            "restart_initial_probability": 0.2
        }))
        .expect_err("disagreeing restart spellings must be rejected");
        assert!(
            err.to_string()
                .contains("restart_fraction cannot differ from restart_initial_probability"),
            "{err}"
        );
    }

    /// A JSON Schema reference document must be refused
    /// rather than run as all defaults.
    #[test]
    fn rejects_json_schema_document() {
        let err = SessionDistributionConfig::from_value(&json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "$id": CONFIG_SCHEMA_ID,
            "title": "Agentic Code Generator Config",
            "type": "object",
            "properties": {"max_prompt_tokens": {"type": "integer"}}
        }))
        .expect_err("a JSON Schema document must be refused");
        assert!(
            err.to_string().contains("JSON Schema reference document"),
            "{err}"
        );
    }

    /// A valid config that merely carries an unknown key still loads, matching
    /// the oracle's permissive `extra="allow"` base model.
    #[test]
    fn accepts_unknown_keys_without_schema_markers() {
        let cfg = SessionDistributionConfig::from_value(&json!({
            "max_prompt_tokens": 100_000,
            "properties": {"note": "not a schema"}
        }))
        .expect("an unknown key without a schema marker must not be refused");
        assert_eq!(cfg.max_prompt_tokens, 100_000);
    }

    /// The oracle's content rule needs the published `$id` *and*
    /// a `properties` key; a bare `$schema` marker alone is
    /// not the published schema, so it must be accepted.
    #[test]
    fn accepts_bare_schema_marker_without_matching_id() {
        let cfg = SessionDistributionConfig::from_value(&json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "properties": {"note": "not the published schema"},
            "max_prompt_tokens": 100_000
        }))
        .expect("a bare $schema marker is not the published schema");
        assert_eq!(cfg.max_prompt_tokens, 100_000);
    }

    /// A present top-level token scalar must be decoded or refused, never
    /// discarded in favor of the default. JSON formatting keeps the offending
    /// value unambiguous and escapes terminal control characters.
    #[test]
    fn rejects_non_integer_top_level_token_scalars() {
        for (field, bad) in [
            ("max_prompt_tokens", json!("garbage")),
            ("block_size", json!("garbage")),
            ("max_prompt_tokens", json!(1.5)),
            ("block_size", json!(null)),
        ] {
            let err = SessionDistributionConfig::from_value(&json!({field: bad.clone()}))
                .expect_err("a non-integer top-level token scalar must be rejected");
            let message = err.to_string();
            assert!(
                message.contains(&format!("{field} must be an integer")),
                "{field}={bad}: {message}"
            );
            assert!(
                message.contains(&bad.to_string()),
                "{field}={bad}: {message}"
            );
        }
    }

    /// Omitted fields retain their defaults, while Pydantic-compatible numeric
    /// strings and integral floats supply the authored values.
    #[test]
    fn accepts_absent_and_lax_top_level_token_scalars() {
        let cfg = SessionDistributionConfig::from_value(&json!({}))
            .expect("absent token scalars retain their defaults");
        assert_eq!(cfg.max_prompt_tokens, 200_000);
        assert_eq!(cfg.block_size, 512);

        let cfg = SessionDistributionConfig::from_value(&json!({
            "max_prompt_tokens": "100000",
            "block_size": 64.0
        }))
        .expect("lax integer spellings are accepted upstream");
        assert_eq!(cfg.max_prompt_tokens, 100_000);
        assert_eq!(cfg.block_size, 64);
    }

    /// The oracle's `SessionDistributionConfig` inherits
    /// `alias_generator=to_camel, populate_by_name=True` (`config/base.py`
    /// lines 21-23), so every multi-word top-level key resolves under its
    /// camelCase
    /// spelling.
    #[test]
    fn accepts_top_level_camel_case_aliases() {
        let cfg = SessionDistributionConfig::from_value(&json!({
            "newTokensPerTurn": {"mean": 4000, "median": 2000, "bias": 1.5},
            "generationLength": {"mean": 600, "median": 400},
            "interTurnDelay": {"agenticFraction": 0.25},
            "maxPromptTokens": 100_000,
            "blockSize": 64,
            "restartInitialProbability": 0.5,
            "restartTurnRange": [3, 9]
        }))
        .expect("camelCase top-level keys resolve");
        assert_eq!(cfg.new_tokens_per_turn.params.mean, 4000.0);
        assert_eq!(cfg.new_tokens_per_turn.params.median, 2000.0);
        assert_eq!(cfg.new_tokens_per_turn.bias, 1.5);
        assert_eq!(cfg.generation_length.mean, 600.0);
        assert_eq!(cfg.generation_length.median, 400.0);
        // Nested keys carry no alias generator upstream, so the camelCase
        // spelling is an ignored extra and the snake_case default stands.
        assert_eq!(cfg.inter_turn_delay.agentic_fraction, 0.7);
        assert_eq!(cfg.max_prompt_tokens, 100_000);
        assert_eq!(cfg.block_size, 64);
        assert_eq!(cfg.restart_initial_probability, 0.5);
        assert_eq!(cfg.restart_turn_range, [3, 9]);
    }

    /// With both spellings authored, Pydantic resolves the alias first, so the
    /// camelCase value is the one the oracle uses.
    #[test]
    fn camel_case_alias_wins_over_snake_case() {
        let cfg = SessionDistributionConfig::from_value(&json!({
            "maxPromptTokens": 100,
            "max_prompt_tokens": 999,
            "blockSize": 1024,
            "block_size": 512
        }))
        .expect("both spellings resolve");
        assert_eq!(cfg.max_prompt_tokens, 100);
        assert_eq!(cfg.block_size, 1024);
    }

    /// A camelCase alias still supplies the top-level object to the nested
    /// models, so a wrong-typed value under it is refused exactly as the
    /// snake_case spelling is.
    #[test]
    fn rejects_bad_values_under_camel_case_aliases() {
        let err = SessionDistributionConfig::from_value(&json!({
            "generationLength": {"mean": "abc", "median": 400}
        }))
        .expect_err("a non-numeric mean under the alias is refused");
        assert!(err.to_string().contains("generation_length.mean"), "{err}");

        let err = SessionDistributionConfig::from_value(&json!({"maxPromptTokens": null}))
            .expect_err("a null alias value is refused, not defaulted");
        assert!(
            err.to_string()
                .contains("max_prompt_tokens must be an integer"),
            "{err}"
        );
    }

    /// The oracle's raw `restart_fraction` check inspects only the snake_case
    /// `restart_initial_probability` key, then lets the field alias win. A
    /// camelCase value therefore overrides `restart_fraction` without the
    /// disagreement error the two snake_case spellings raise.
    #[test]
    fn camel_case_restart_probability_wins_without_disagreement() {
        let cfg = SessionDistributionConfig::from_value(&json!({
            "restart_fraction": 0.1,
            "restartInitialProbability": 0.4
        }))
        .expect("the alias is outside the raw disagreement check");
        assert_eq!(cfg.restart_initial_probability, 0.4);

        let err = SessionDistributionConfig::from_value(&json!({
            "restart_fraction": 0.1,
            "restart_initial_probability": 0.4
        }))
        .expect_err("the two snake_case spellings still disagree");
        assert!(
            err.to_string()
                .contains("restart_fraction cannot differ from restart_initial_probability"),
            "{err}"
        );
    }

    /// A negative `num_groups` must be rejected, not silently
    /// replaced by the 50 default (`Value::as_u64` returned `None` for it).
    #[test]
    fn rejects_negative_num_groups() {
        let err = SessionDistributionConfig::from_value(&json!({
            "cache": {"layer1_5_groups": {"num_groups": -5}}
        }))
        .expect_err("a negative num_groups must be rejected");
        assert!(err.to_string().contains("num_groups must be >= 1"), "{err}");
    }

    #[test]
    fn rejects_zero_num_groups() {
        let err = SessionDistributionConfig::from_value(&json!({
            "cache": {"layer1_5_groups": {"num_groups": 0}}
        }))
        .expect_err("num_groups 0 must be rejected");
        assert!(err.to_string().contains("num_groups must be >= 1"), "{err}");
    }

    /// A wrong-typed `num_groups` must not silently become the default.
    #[test]
    fn rejects_non_integer_num_groups() {
        let err = SessionDistributionConfig::from_value(&json!({
            "cache": {"layer1_5_groups": {"num_groups": "many"}}
        }))
        .expect_err("a non-integer num_groups must be rejected");
        assert!(
            err.to_string().contains("num_groups must be an integer"),
            "{err}"
        );
    }

    /// Pydantic's lax mode accepts an integral float and a numeric string; the
    /// oracle accepts both, so parity requires accepting them too.
    #[test]
    fn accepts_lax_num_groups() {
        let cfg = SessionDistributionConfig::from_value(&json!({
            "cache": {"layer1_5_groups": {"num_groups": 7.0}}
        }))
        .expect("an integral float num_groups is accepted upstream");
        assert_eq!(cfg.cache.layer1_5_groups.num_groups, 7);
        let cfg = SessionDistributionConfig::from_value(&json!({
            "cache": {"layer1_5_groups": {"num_groups": "9"}}
        }))
        .expect("a numeric string num_groups is accepted upstream");
        assert_eq!(cfg.cache.layer1_5_groups.num_groups, 9);
    }

    /// Pydantic's lax `float` field coerces a numeric string, so a
    /// quoted `mean`/`median` loads upstream (`1000.0`) instead of being refused
    /// with a message claiming the field is missing.
    #[test]
    fn accepts_lax_lognormal_mean_median() {
        let cfg = SessionDistributionConfig::from_value(&json!({
            "generation_length": {"mean": "1000", "median": "1000", "max": "1500"}
        }))
        .expect("a numeric-string mean/median is accepted upstream");
        assert_eq!(cfg.generation_length.mean, 1000.0);
        assert_eq!(cfg.generation_length.median, 1000.0);
        let cfg = SessionDistributionConfig::from_value(&json!({
            "cache": {"layer2": {"mean": "4000", "median": 2000}}
        }))
        .expect("a numeric-string mean is accepted upstream");
        assert_eq!(cfg.cache.layer2.mean, 4000.0);
    }

    /// `mu`/`sigma` are lax `float | None` fields upstream, so a
    /// quoted numeric pair loads as the authored values instead of being read
    /// as absent and refused with the pairing message. The pairing check must
    /// run on the *coerced* values, so a quoted pair is honored, not refused.
    #[test]
    fn accepts_lax_lognormal_mu_sigma() {
        let cfg = SessionDistributionConfig::from_value(&json!({
            "generation_length": {"mean": 1000, "median": 900, "mu": "6.8", "sigma": 0.1}
        }))
        .expect("a quoted mu is accepted upstream");
        assert_eq!(cfg.generation_length.mu, 6.8);
        assert_eq!(cfg.generation_length.sigma, 0.1);

        let cfg = SessionDistributionConfig::from_value(&json!({
            "generation_length": {"mean": 1000, "median": 900, "mu": 6.8, "sigma": "0.1"}
        }))
        .expect("a quoted sigma is accepted upstream");
        assert_eq!(cfg.generation_length.mu, 6.8);
        assert_eq!(cfg.generation_length.sigma, 0.1);

        let cfg = SessionDistributionConfig::from_value(&json!({
            "generation_length": {"mean": 1000, "median": 900, "mu": "6.8", "sigma": "0.1"}
        }))
        .expect("a fully quoted pair is accepted upstream");
        assert_eq!(cfg.generation_length.mu, 6.8);
        assert_eq!(cfg.generation_length.sigma, 0.1);

        let cfg = SessionDistributionConfig::from_value(&json!({
            "cache": {"layer2": {"mean": 10000, "median": 5000, "mu": "8.5", "sigma": 1.0}}
        }))
        .expect("a quoted layer2 mu is accepted upstream");
        assert_eq!(cfg.cache.layer2.mu, 8.5);
    }

    /// `mu`/`sigma` are `float | None` upstream, so an explicit
    /// `null` is the Optional `None` (absent), not a value. The pairing check
    /// therefore fires on a lone `null` and passes when both are `null`.
    #[test]
    fn mu_sigma_null_is_absent_for_pairing() {
        let err = SessionDistributionConfig::from_value(&json!({
            "generation_length": {"mean": 1000, "median": 900, "mu": null, "sigma": 0.1}
        }))
        .expect_err("a null mu with a supplied sigma is a lone pair");
        assert!(
            err.to_string()
                .contains("mu and sigma must be supplied as a pair"),
            "{err}"
        );

        let cfg = SessionDistributionConfig::from_value(&json!({
            "generation_length": {"mean": 1000, "median": 900, "mu": null, "sigma": null}
        }))
        .expect("a null pair is absent upstream, so mu/sigma are derived");
        assert_eq!(cfg.generation_length.mu, 900f64.ln());
    }

    /// A genuinely non-numeric `mu`/`sigma` must name the field and
    /// the offending value, not claim the pair is incomplete. This holds even
    /// when the other half is absent, matching the oracle's field-level refusal.
    #[test]
    fn rejects_non_numeric_lognormal_mu_sigma() {
        let err = SessionDistributionConfig::from_value(&json!({
            "generation_length": {"mean": 1000, "median": 900, "mu": "abc", "sigma": 0.1}
        }))
        .expect_err("a non-numeric mu must be rejected");
        let msg = err.to_string();
        assert!(msg.contains("generation_length.mu"), "{msg}");
        assert!(msg.contains("must be a finite number"), "{msg}");
        assert!(msg.contains("abc"), "{msg}");
        assert!(!msg.contains("as a pair"), "{msg}");

        let err = SessionDistributionConfig::from_value(&json!({
            "generation_length": {"mean": 1000, "median": 900, "mu": 6.8, "sigma": "zz"}
        }))
        .expect_err("a non-numeric sigma must be rejected");
        let msg = err.to_string();
        assert!(msg.contains("generation_length.sigma"), "{msg}");
        assert!(msg.contains("must be a finite number"), "{msg}");
        assert!(!msg.contains("as a pair"), "{msg}");

        let err = SessionDistributionConfig::from_value(&json!({
            "generation_length": {"mean": 1000, "median": 900, "mu": "abc"}
        }))
        .expect_err("a lone non-numeric mu is refused for its value, not its pairing");
        let msg = err.to_string();
        assert!(msg.contains("generation_length.mu"), "{msg}");
        assert!(msg.contains("must be a finite number"), "{msg}");
        assert!(!msg.contains("as a pair"), "{msg}");
    }

    /// The pairing refusal still fires when exactly one half is
    /// genuinely absent, and the message is honest for that case.
    #[test]
    fn rejects_lone_lognormal_mu_sigma() {
        for lone in [
            json!({"mean": 1000, "median": 900, "mu": 6.8}),
            json!({"mean": 1000, "median": 900, "sigma": 0.1}),
        ] {
            let err = SessionDistributionConfig::from_value(&json!({
                "generation_length": lone
            }))
            .expect_err("a lone mu/sigma must be rejected");
            assert!(
                err.to_string()
                    .contains("mu and sigma must be supplied as a pair"),
                "{err}"
            );
        }
    }

    /// The four `turns` scalars are lax `int` fields upstream, so
    /// `"10"` is `10` — not a silent `0` that `validate` then reports as a value
    /// the user never wrote.
    #[test]
    fn accepts_lax_turns_scalars() {
        let cfg = SessionDistributionConfig::from_value(&json!({
            "turns": {"mean": "10", "median": "10", "min": "5", "max": "20"}
        }))
        .expect("numeric-string turns scalars are accepted upstream");
        let turns = cfg.turns.expect("turns mode is set");
        assert_eq!(
            (turns.mean, turns.median, turns.min, turns.max),
            (10, 10, 5, 20)
        );
        let cfg = SessionDistributionConfig::from_value(&json!({
            "turns": {"mean": 10.0, "median": 10, "min": 5, "max": 20}
        }))
        .expect("an integral float turns scalar is accepted upstream");
        assert_eq!(cfg.turns.expect("turns mode is set").mean, 10);
    }

    /// A genuinely non-numeric `mean` must name the field and the
    /// offending value, not claim the field is absent.
    #[test]
    fn rejects_non_numeric_lognormal_mean() {
        let err = SessionDistributionConfig::from_value(&json!({
            "generation_length": {"mean": "abc", "median": 1000}
        }))
        .expect_err("a non-numeric mean must be rejected");
        let msg = err.to_string();
        assert!(msg.contains("generation_length.mean"), "{msg}");
        assert!(msg.contains("must be a finite number"), "{msg}");
        assert!(msg.contains("abc"), "{msg}");
        assert!(!msg.contains("require"), "{msg}");

        let err = SessionDistributionConfig::from_value(&json!({
            "generation_length": {"median": 1000}
        }))
        .expect_err("a missing mean must be rejected");
        assert!(err.to_string().contains("generation_length.mean"), "{err}");
    }

    /// A non-finite `mean` would satisfy every ordering bound
    /// (`NaN` compares false) and reach the sampler, so it fails closed.
    #[test]
    fn rejects_non_finite_lognormal_mean() {
        for bad in ["nan", "inf", "Infinity"] {
            let err = SessionDistributionConfig::from_value(&json!({
                "generation_length": {"mean": bad, "median": 1000}
            }))
            .expect_err("a non-finite mean must be rejected");
            assert!(
                err.to_string().contains("must be a finite number"),
                "{bad}: {err}"
            );
        }
    }

    /// A genuinely non-integral `turns` scalar must name the field
    /// and the offending value.
    #[test]
    fn rejects_non_integer_turns_scalar() {
        let err = SessionDistributionConfig::from_value(&json!({
            "turns": {"mean": 10.5, "median": 10, "min": 5, "max": 20}
        }))
        .expect_err("a fractional turns.mean must be rejected");
        let msg = err.to_string();
        assert!(msg.contains("turns.mean"), "{msg}");
        assert!(msg.contains("must be an integer"), "{msg}");
        assert!(msg.contains("10.5"), "{msg}");

        let err = SessionDistributionConfig::from_value(&json!({
            "turns": {"mean": 10, "median": 10, "min": 5}
        }))
        .expect_err("a missing turns.max must be rejected");
        assert!(err.to_string().contains("turns.max"), "{err}");
    }

    /// A non-object `turns` names the object, not a sub-field.
    #[test]
    fn rejects_non_object_turns() {
        let err = SessionDistributionConfig::from_value(&json!({"turns": "x"}))
            .expect_err("a non-object turns must be rejected");
        assert!(err.to_string().contains("turns must be an object"), "{err}");
    }

    /// `restart_turn_range` is a two-element `list[int]` upstream;
    /// a wrong length is an error, not a silent default.
    #[test]
    fn rejects_restart_turn_range_wrong_length() {
        for bad in [json!([10]), json!([1, 2, 3])] {
            let err = SessionDistributionConfig::from_value(&json!({
                "restart_turn_range": bad
            }))
            .expect_err("a non-2-element restart_turn_range must be rejected");
            assert!(
                err.to_string().contains("restart_turn_range"),
                "{bad}: {err}"
            );
        }
    }

    #[test]
    fn rejects_restart_turn_range_wrong_type() {
        let err = SessionDistributionConfig::from_value(&json!({
            "restart_turn_range": ["a", "b"]
        }))
        .expect_err("a non-integer restart_turn_range element must be rejected");
        assert!(err.to_string().contains("must be an integer"), "{err}");
        let err = SessionDistributionConfig::from_value(&json!({
            "restart_turn_range": "5,15"
        }))
        .expect_err("a non-array restart_turn_range must be rejected");
        assert!(err.to_string().contains("must be a list"), "{err}");
    }

    /// A wrong-typed restart spelling must not silently bypass the
    /// disagreement check — upstream a string never equals a number, so the raw
    /// values disagree and the load raises.
    #[test]
    fn rejects_restart_spelling_type_mismatch() {
        let err = SessionDistributionConfig::from_value(&json!({
            "restart_fraction": 0.1,
            "restart_initial_probability": "0.1"
        }))
        .expect_err("a wrong-typed spelling must not bypass the disagreement check");
        assert!(
            err.to_string()
                .contains("restart_fraction cannot differ from restart_initial_probability"),
            "{err}"
        );
    }

    /// A lone wrong-typed restart value is an error, not a silent 0.0 default.
    #[test]
    fn rejects_non_numeric_restart_probability() {
        let err = SessionDistributionConfig::from_value(&json!({
            "restart_initial_probability": "half"
        }))
        .expect_err("a non-numeric restart_initial_probability must be rejected");
        assert!(err.to_string().contains("must be a number"), "{err}");
    }

    /// Lax coercion parity: a numeric string is accepted upstream.
    #[test]
    fn accepts_lax_restart_probability() {
        let cfg = SessionDistributionConfig::from_value(&json!({
            "restart_initial_probability": "0.5"
        }))
        .expect("a numeric string restart probability is accepted upstream");
        assert_eq!(cfg.restart_initial_probability, 0.5);
    }

    /// An explicit `null` for `restart_initial_probability` is absent upstream;
    /// a present `restart_fraction` still supplies the value.
    #[test]
    fn accepts_null_restart_probability_with_fraction() {
        let cfg = SessionDistributionConfig::from_value(&json!({
            "restart_fraction": 0.1,
            "restart_initial_probability": null
        }))
        .expect("a null restart_initial_probability is absent upstream");
        assert_eq!(cfg.restart_initial_probability, 0.1);
    }

    /// A lone `null` `restart_initial_probability` is an error upstream: the
    /// oracle's null tolerance lives inside its `if "restart_fraction" in data`
    /// block, so with no `restart_fraction` the `None` reaches the `float` field
    /// and fails instead of defaulting to 0.0.
    #[test]
    fn rejects_lone_null_restart_probability() {
        let err = SessionDistributionConfig::from_value(&json!({
            "restart_initial_probability": null
        }))
        .expect_err("a lone null restart_initial_probability must be rejected");
        assert!(err.to_string().contains("must be a number"), "{err}");
    }

    /// The other side of the same rule: a lone `null` `restart_fraction` is
    /// assigned to `restart_initial_probability` upstream and fails there too.
    #[test]
    fn rejects_lone_null_restart_fraction() {
        let err = SessionDistributionConfig::from_value(&json!({
            "restart_fraction": null
        }))
        .expect_err("a lone null restart_fraction must be rejected");
        assert!(err.to_string().contains("must be a number"), "{err}");
    }

    /// The disagreement path with a `null` on the `restart_fraction` side: a
    /// real `restart_initial_probability` disagrees with the `null`, so the
    /// oracle's pre-coercion `!=` raises. The port's
    /// `!rip.is_null()` guard only skips the check for a `null` *rip*, so this
    /// cell must still refuse.
    #[test]
    fn rejects_null_restart_fraction_with_probability() {
        let err = SessionDistributionConfig::from_value(&json!({
            "restart_fraction": null,
            "restart_initial_probability": 0.1
        }))
        .expect_err("a null restart_fraction against a real probability must be rejected");
        assert!(
            err.to_string()
                .contains("restart_fraction cannot differ from restart_initial_probability"),
            "{err}"
        );
    }

    /// A present-but-non-object value for a nested config
    /// object must be refused, not silently collapsed to the whole default
    /// sub-tree. The oracle's model validation rejects each of these.
    #[test]
    fn rejects_non_object_nested_configs() {
        for bad in [json!("default"), json!(null), json!([1, 2]), json!(true)] {
            let err = SessionDistributionConfig::from_value(&json!({"cache": bad}))
                .expect_err("a non-object cache must be rejected");
            assert!(
                err.to_string().contains("cache must be an object"),
                "{bad}: {err}"
            );
            let err = SessionDistributionConfig::from_value(&json!({"inter_turn_delay": bad}))
                .expect_err("a non-object inter_turn_delay must be rejected");
            assert!(
                err.to_string()
                    .contains("inter_turn_delay must be an object"),
                "{bad}: {err}"
            );
            let err = SessionDistributionConfig::from_value(&json!({
                "cache": {"layer1_5_groups": bad}
            }))
            .expect_err("a non-object layer1_5_groups must be rejected");
            assert!(
                err.to_string()
                    .contains("cache.layer1_5_groups must be an object"),
                "{bad}: {err}"
            );
        }
        // `reset` is Optional upstream: a `null` is `None`, but a non-null
        // wrong-typed value is refused.
        for bad in [json!("x"), json!(true), json!([1, 2])] {
            let err = SessionDistributionConfig::from_value(&json!({"reset": bad}))
                .expect_err("a wrong-typed reset must be rejected");
            assert!(
                err.to_string().contains("reset must be an object"),
                "{bad}: {err}"
            );
        }
    }

    /// The oracle resolves a *bundled* config name before the path check
    /// (`config.py`), and `test_load_bundled_default` pins the packaged
    /// `configs/default.json` values. `--config default` must load that file, not
    /// the model defaults a bare `SessionDistributionConfig()` carries.
    #[test]
    fn bundled_default_name_loads_the_packaged_config() {
        let cfg = SessionDistributionConfig::load("default").expect("bundled default must load");
        assert_eq!(cfg.max_prompt_tokens, 167_000);
        assert_eq!(cfg.inter_turn_delay.agentic_delay.mean, 2_500.0);
        assert_eq!(cfg.inter_turn_delay.human_delay.mean, 40_000.0);
        // The values that distinguish the packaged file from the model default.
        assert_eq!(cfg.new_tokens_per_turn.params.mean, 6_000.0);
        assert_eq!(cfg.new_tokens_per_turn.bias, 1.1);
        assert_eq!(cfg.generation_length.mean, 1_000.0);
        assert_eq!(cfg.cache.layer1_5_tokens, 0);
        assert_eq!(cfg.cache.layer2.mean, 15_000.0);
        assert_eq!(cfg.cache.layer1_5_groups.num_groups, 1);
        assert_eq!(cfg.cache.layer1_5_groups.zipf_alpha, 0.6);

        let defaults = SessionDistributionConfig::default();
        assert_ne!(
            cfg.max_prompt_tokens, defaults.max_prompt_tokens,
            "the bundled default must not be the model default"
        );
        assert_ne!(
            cfg.new_tokens_per_turn.params.mean,
            defaults.new_tokens_per_turn.params.mean
        );
    }

    /// The packaged config must satisfy the same model bounds as any authored
    /// one, so the bundled route cannot synthesize from an invalid config.
    #[test]
    fn bundled_default_validates() {
        SessionDistributionConfig::load("default")
            .expect("bundled default must load")
            .validate()
            .expect("the bundled default must satisfy the model bounds");
    }

    /// The oracle refuses `--config spec` by name as a schema reference
    /// (`test_spec_json_is_not_loadable_config`), not as a missing file.
    #[test]
    fn spec_bundled_name_is_refused_as_a_schema_reference() {
        let err = SessionDistributionConfig::load("spec")
            .expect_err("the bundled schema reference must be refused");
        assert!(err.to_string().contains("JSON Schema reference"), "{err}");
    }

    /// An unknown name reports the bundled names it could have matched, as the
    /// oracle's `FileNotFoundError` does.
    #[test]
    fn unknown_name_lists_the_bundled_configs() {
        let err = SessionDistributionConfig::load("no-such-config")
            .expect_err("an unknown name must be refused");
        let message = err.to_string();
        assert!(
            message.contains("Config 'no-such-config' not found"),
            "{message}"
        );
        assert!(
            message.contains("Bundled configs: ['default']"),
            "{message}"
        );
        assert!(message.contains("Or provide a file path"), "{message}");
    }

    /// The schema reference is not a loadable config, so it is not listed.
    #[test]
    fn list_bundled_configs_excludes_the_schema_reference() {
        assert_eq!(list_bundled_configs(), vec!["default"]);
    }

    /// The oracle probes the bundled directory before the path check
    /// (`config.py`), so a file named `default` in the working directory
    /// must not shadow the packaged config. Every path is reported as existing
    /// here, which is the strongest case for the file branch to win if the
    /// precedence were reversed.
    #[test]
    fn bundled_name_wins_over_a_same_named_file() {
        match resolve_source("default", |_| true) {
            Some(ConfigSource::Bundled(body)) => {
                assert!(body.contains("\"max_prompt_tokens\": 167000"), "{body}");
            }
            _ => panic!("a bundled name must resolve before the path check"),
        }
        match resolve_source("custom.json", |_| true) {
            Some(ConfigSource::File(p)) => assert_eq!(p, PathBuf::from("custom.json")),
            _ => panic!("a non-bundled name must fall through to the path check"),
        }
        assert!(
            resolve_source("custom.json", |_| false).is_none(),
            "a name that is neither bundled nor an existing file must not resolve"
        );
    }

    /// The counterpart: an explicit `null` `reset` is the Optional `None`
    /// upstream, and an object-shaped nested config still loads its defaults.
    #[test]
    fn accepts_null_reset_and_object_nested_configs() {
        let cfg = SessionDistributionConfig::from_value(&json!({"reset": null}))
            .expect("a null reset is the Optional None upstream");
        assert!(cfg.reset.is_none());

        let cfg = SessionDistributionConfig::from_value(&json!({
            "cache": {"layer1_5_groups": {}},
            "inter_turn_delay": {},
            "reset": {}
        }))
        .expect("object-shaped nested configs must load their defaults");
        assert_eq!(cfg.cache.layer1_5_groups.num_groups, 50);
        assert_eq!(cfg.inter_turn_delay.agentic_fraction, 0.7);
        assert_eq!(cfg.reset.expect("reset default").base_probability, 0.02);
    }
}
