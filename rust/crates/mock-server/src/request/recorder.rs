// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! In-process per-request ISL / requested-OSL recorder, ported from the
//! pinned oracle.
//!
//! Enabled by `--record-requests PATH`; tokenizes each incoming request inline
//! with the configured tokenizer, appends one JSONL record per request, and
//! writes a per-endpoint distribution summary to `<path>.summary.json` on
//! shutdown. Requires a real tokenizer (the flag law rejects
//! `--no-tokenizer`) and forces `--workers=1`.
//!
//! Record key order, summary shape, histogram bucketing, quantile method
//! (inclusive, n=100), and the stdout rendering all mirror the oracle.
//! Routes the oracle never records (`/v1/videos*`, image retrieval,
//! custom-multimodal, and the native-only ollama/kserve/sagemaker surfaces)
//! produce no rows; Anthropic messages record with empty ids and
//! `tokenization_mode: "unsupported_request"`, exactly as the oracle does.

use std::collections::HashMap;
use std::io::Write;
use std::sync::Arc;

use aiperf_core::cpython_compat::repr::value_str;
use aiperf_core::cpython_compat::round::round_digits;

use aiperf_core::model::exchange::TextTokenizer;
use parking_lot::Mutex;
use serde::Serialize;
use serde_json::Value;

/// One request header captured for the body sidecar, in the order the HTTP
/// layer yields it (insertion order, which is wire order for a parsed
/// request), preserving multiplicity: a repeated name appears once per value.
///
/// Names are lowercased by `http::HeaderName` (the HTTP layer normalizes
/// casing before the recorder sees the request); values are decoded as UTF-8
/// with invalid bytes replaced by U+FFFD.
pub type RecordedHeaders = [(String, String)];

/// Credential-bearing header names whose values are replaced with
/// [`REDACTED_VALUE`] before a row is written. The sidecar is already opt-in
/// and private (mode 0600), but the parity comparisons never need these
/// values, so they are not persisted in cleartext. Names, order and
/// multiplicity are preserved.
const REDACTED_HEADER_NAMES: &[&str] = &[
    "authorization",
    "proxy-authorization",
    "api-key",
    "x-api-key",
    "cookie",
];

/// Replacement written in place of a redacted header value.
const REDACTED_VALUE: &str = "[REDACTED]";

/// Whether `name` names a credential-bearing header (case-insensitive).
fn is_redacted_header(name: &str) -> bool {
    REDACTED_HEADER_NAMES
        .iter()
        .any(|candidate| name.eq_ignore_ascii_case(candidate))
}

/// Histogram bucketing rule (oracle `_HISTOGRAM_MIN_BINS`).
const HISTOGRAM_MIN_BINS: usize = 10;
/// Histogram bucketing rule (oracle `_HISTOGRAM_MAX_BIN_WIDTH`).
const HISTOGRAM_MAX_BIN_WIDTH: f64 = 100.0;
/// Vocab-shape bucket count (oracle `_compute_shape_80`).
const SHAPE_BUCKETS: usize = 80;

/// The OSL-shaping fields captured per request, with `None` for fields that
/// do not apply to the request type (oracle `_extract_osl_fingerprint`).
#[derive(Debug, Clone, Default)]
pub struct OslFingerprint {
    /// `max_tokens` as sent (TGI reports `parameters.max_new_tokens` here).
    pub max_tokens: Option<u64>,
    /// `max_completion_tokens` as sent (Responses reports `max_output_tokens` here).
    pub max_completion_tokens: Option<u64>,
    /// `min_tokens` as sent.
    pub min_tokens: Option<u64>,
    /// `ignore_eos` as sent; chat/completion/TGI carry a bool, other types null.
    pub ignore_eos: Option<bool>,
    /// `reasoning_effort` as sent.
    pub reasoning_effort: Option<String>,
}

/// One JSONL row; field order matches the oracle's `orjson.dumps` dict.
#[derive(Serialize)]
struct Record {
    ts: f64,
    request_id: String,
    endpoint: String,
    model: String,
    isl: usize,
    requested_osl: Option<u64>,
    max_tokens: Option<u64>,
    max_completion_tokens: Option<u64>,
    min_tokens: Option<u64>,
    ignore_eos: Option<bool>,
    reasoning_effort: Option<String>,
    stream: Option<bool>,
    tokenization_mode: &'static str,
}

/// Per-endpoint accumulators (oracle `RequestRecorder`'s dict-of-lists).
#[derive(Default)]
struct EndpointStats {
    isls: Vec<u64>,
    osls: Vec<u64>,
    min_tokens: Vec<u64>,
    streamed: u64,
    ignore_eos: u64,
    /// Insertion-ordered, mirroring Python's `Counter` dict view.
    reasoning_efforts: Vec<(String, u64)>,
    vocab_counts: HashMap<u32, u64>,
    /// First-seen id order, for the `most_common` tie-break.
    vocab_first_seen: Vec<u32>,
}

/// The recorder: one producer (the flag law forces `--workers=1`), so plain
/// mutexes around the file handle and stats are sufficient.
pub struct RequestRecorder {
    file: Mutex<std::fs::File>,
    stats: Mutex<RecorderStats>,
    tokenizer: Arc<dyn TextTokenizer>,
    vocab_size: Option<u64>,
    path: String,
    body_file: Option<Mutex<std::fs::File>>,
}

#[derive(Default)]
struct RecorderStats {
    total: u64,
    per_endpoint: HashMap<String, EndpointStats>,
}

impl RequestRecorder {
    /// Truncate-open the JSONL path and capture the tokenizer's vocab size
    /// (oracle: `Tokenizer.from_pretrained` + vocab introspection; the
    /// summary falls back to observed-max + 1 when the tokenizer does not
    /// declare a size).
    pub fn open(
        path: &str,
        tokenizer: Arc<dyn TextTokenizer>,
        record_bodies: bool,
    ) -> std::io::Result<Self> {
        // Create-new must succeed before the established request JSONL is
        // truncated: a sidecar collision must not destroy prior recordings.
        let body_path = format!("{path}.bodies.jsonl");
        let body_file = if record_bodies {
            let mut options = std::fs::OpenOptions::new();
            options.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                options.mode(0o600);
            }
            Some(Mutex::new(options.open(&body_path)?))
        } else {
            None
        };
        let file = match std::fs::File::create(path) {
            Ok(file) => file,
            Err(error) => {
                if body_file.is_some() {
                    // Close before unlinking for platforms that refuse deletion
                    // of open files. This path was just create-new acquired.
                    drop(body_file);
                    if let Err(cleanup_error) = std::fs::remove_file(&body_path) {
                        tracing::warn!(path = %body_path, error = %cleanup_error, "failed to remove unused body sidecar after recorder open failure");
                    }
                }
                return Err(error);
            }
        };
        let vocab_size = tokenizer.vocab_size().map(u64::from);
        tracing::info!(
            path,
            tokenizer = tokenizer.name(),
            "Request recorder writing"
        );
        Ok(Self {
            file: Mutex::new(file),
            stats: Mutex::new(RecorderStats::default()),
            tokenizer,
            vocab_size,
            path: path.to_string(),
            body_file,
        })
    }

    /// Record one decoded JSON inference payload, its initial HTTP status, and
    /// — when the caller supplies them — the request headers.
    ///
    /// `headers` is `None` unless `--record-request-headers` is enabled, and
    /// the `headers` field is then omitted entirely, so rows written without
    /// the flag keep the pre-existing `endpoint`/`request_body`/`status`
    /// shape. Header values whose name is in the module's redaction list are
    /// written as `[REDACTED]`. SSE errors after HTTP 200 are not inferred.
    pub fn record_body(
        &self,
        endpoint: &str,
        body: &Value,
        status: u16,
        headers: Option<&RecordedHeaders>,
    ) {
        let Some(file) = &self.body_file else {
            return;
        };
        #[derive(Serialize)]
        struct BodyRecord<'a> {
            endpoint: &'a str,
            request_body: &'a Value,
            status: u16,
            #[serde(skip_serializing_if = "Option::is_none")]
            headers: Option<Vec<(&'a str, &'a str)>>,
        }
        let headers = headers.map(|headers| {
            headers
                .iter()
                .map(|(name, value)| {
                    let value = if is_redacted_header(name) {
                        REDACTED_VALUE
                    } else {
                        value.as_str()
                    };
                    (name.as_str(), value)
                })
                .collect()
        });
        let row = BodyRecord {
            endpoint,
            request_body: body,
            status,
            headers,
        };
        let mut line = match serde_json::to_vec(&row) {
            Ok(line) => line,
            Err(error) => {
                tracing::warn!(%endpoint, %error, "request body recorder serialization failed");
                return;
            }
        };
        line.push(b'\n');
        let mut file = file.lock();
        if let Err(error) = file.write_all(&line).and_then(|()| file.flush()) {
            tracing::warn!(%endpoint, %error, "request body recorder write failed");
        }
    }

    /// The tokenizer the recorder encodes with (handlers use it to derive
    /// oracle-semantics prompt ids for their request types).
    pub fn tokenizer(&self) -> &Arc<dyn TextTokenizer> {
        &self.tokenizer
    }

    /// Tokenize-free record append (ids already resolved by the caller).
    #[expect(clippy::too_many_arguments)]
    pub fn record_ids(
        &self,
        ts: f64,
        endpoint: &str,
        request_id: &str,
        model: &str,
        ids: &[u32],
        tokenization_mode: &'static str,
        stream: Option<bool>,
        fingerprint: &OslFingerprint,
    ) {
        let isl = ids.len() as u64;
        let requested_osl = fingerprint.max_completion_tokens.or(fingerprint.max_tokens);
        let mut stats = self.stats.lock();
        let ep = stats.per_endpoint.entry(endpoint.to_string()).or_default();
        ep.isls.push(isl);
        for id in ids {
            // One map probe per token: a fresh id is recorded in first-seen
            // order and seeded at 1, a repeat id just increments its tally.
            match ep.vocab_counts.entry(*id) {
                std::collections::hash_map::Entry::Vacant(slot) => {
                    ep.vocab_first_seen.push(*id);
                    slot.insert(1);
                }
                std::collections::hash_map::Entry::Occupied(mut slot) => {
                    *slot.get_mut() += 1;
                }
            }
        }
        if let Some(osl) = requested_osl {
            ep.osls.push(osl);
        }
        if let Some(min) = fingerprint.min_tokens {
            ep.min_tokens.push(min);
        }
        if stream == Some(true) {
            ep.streamed += 1;
        }
        if fingerprint.ignore_eos == Some(true) {
            ep.ignore_eos += 1;
        }
        if let Some(effort) = &fingerprint.reasoning_effort {
            if let Some(entry) = ep.reasoning_efforts.iter_mut().find(|(k, _)| k == effort) {
                entry.1 += 1;
            } else {
                ep.reasoning_efforts.push((effort.clone(), 1));
            }
        }
        stats.total += 1;
        drop(stats);

        let record = Record {
            ts,
            request_id: request_id.to_string(),
            endpoint: endpoint.to_string(),
            model: model.to_string(),
            isl: isl as usize,
            requested_osl,
            max_tokens: fingerprint.max_tokens,
            max_completion_tokens: fingerprint.max_completion_tokens,
            min_tokens: fingerprint.min_tokens,
            ignore_eos: fingerprint.ignore_eos,
            reasoning_effort: fingerprint.reasoning_effort.clone(),
            stream,
            tokenization_mode,
        };
        let mut file = self.file.lock();
        // `Record` is a plain derived struct of strings/integers/options.
        let mut line = crate::wire_json::to_vec(&record);
        line.push(b'\n');
        // Per-record flush mirrors the oracle: SIGKILL only loses the
        // in-flight record.
        if let Err(error) = file.write_all(&line).and_then(|()| file.flush()) {
            tracing::warn!(%endpoint, error = %error, "request recorder write failed");
        }
    }

    /// Write `<path>.summary.json` and print the distribution summary,
    /// mirroring the oracle's `close()`.
    pub fn close(&self) {
        let stats = self.stats.lock();
        let summary = build_summary(&stats, self.vocab_size, &*self.tokenizer);
        let summary_path = format!("{}.summary.json", self.path);
        match serde_json::to_string_pretty(&summary) {
            Ok(text) => {
                if let Err(error) = std::fs::write(&summary_path, format!("{text}\n")) {
                    tracing::warn!(path = %summary_path, error = %error, "request recorder summary write failed");
                }
            }
            Err(error) => tracing::warn!(error = %error, "request recorder summary build failed"),
        }
        drop(stats);
        print_summary(&summary);
    }
}

/// CPython's `statistics.quantiles(data, n=100, method="inclusive")` for one
/// percentile index (CPython 3.12):
/// `j, delta = divmod(i * m, n)`; `(data[j] * (n - delta) + data[j+1] * delta) / n`.
/// Integer arithmetic through the numerator, one correctly-rounded division.
/// EXACTNESS BOUND: bit-identical to CPython only while
/// `value·100 < 2^53` (≈9e13). CPython computes the numerator in exact
/// integer arithmetic and rounds once at the final `/ n` division; this
/// port converts the data to f64 first, so past ~9e13 the conversion (and
/// the f64 numerator arithmetic) can round 1 ulp differently.
/// `requested_osl`/`min_tokens` are client-controlled — only absurd caps
/// past ~9e13 hit this.
fn inclusive_quantile(sorted: &[f64], percentile: u64) -> f64 {
    let m = sorted.len() as u128 - 1;
    let i_m = percentile as u128 * m;
    let j = (i_m / 100) as usize;
    let delta = (i_m % 100) as f64;
    if delta == 0.0 {
        return sorted[j];
    }
    (sorted[j] * (100.0 - delta) + sorted[j + 1] * delta) / 100.0
}

/// Exact integer square root (Newton), for `float_sqrt_of_frac`.
fn isqrt_u128(n: u128) -> u128 {
    if n == 0 {
        return 0;
    }
    let mut x = n;
    // x + 1 cannot wrap: n // m is always well below u128::MAX here.
    let mut y = x.div_ceil(2);
    while y < x {
        x = y;
        y = (x + n / x) / 2;
    }
    x
}

/// CPython `statistics._integer_sqrt_of_frac_rto`: floor of sqrt(n/m),
/// round-to-odd (`a | (a²m != n)` — exactness checked without big-int
/// overflow: n == a²m iff n % m == 0 and a² == n // m).
fn integer_sqrt_of_frac_rto(n: u128, m: u128) -> u128 {
    let a = isqrt_u128(n / m);
    let exact = n.is_multiple_of(m) && a * a == n / m;
    a | u128::from(!exact)
}

/// CPython `statistics._float_sqrt_of_frac(n, m)`: the correctly rounded
/// sqrt of a rational via 109-bit integer staging and round-to-odd
/// (bugs.python.org/msg407078). The u128 staging holds while the shifted
/// operands fit; beyond it the candidate path takes over, which is exact by
/// construction (limb-verified comparisons), so the result is bit-identical
/// to CPython at every magnitude.
fn float_sqrt_of_frac(n: u128, m: u128) -> f64 {
    if n == 0 || m == 0 {
        return 0.0;
    }
    // Fast path: CPython's 109-bit staged round-to-odd (bit-identical). When
    // the staging would overflow u128, fall through to the candidate path,
    // which is exact by construction, not an approximation.
    if let Some(exact) = staged_sqrt(n, m) {
        return exact;
    }
    candidate_sqrt(n, m)
}

/// CPython `statistics._float_sqrt_of_frac` verbatim; `None` when the
/// 109-bit staging does not fit in u128.
fn staged_sqrt(n: u128, m: u128) -> Option<f64> {
    let bit_len = |x: u128| 128_i64 - i64::from(x.leading_zeros() as u8);
    let q = (bit_len(n) - bit_len(m) - 109).div_euclid(2);
    if q >= 0 {
        let shift = (2 * q) as u32;
        let shifted_m = m.checked_shl(shift)?;
        if shift >= 128 {
            return None;
        }
        let root = integer_sqrt_of_frac_rto(n, shifted_m);
        Some((root as f64) * 2.0_f64.powi(q as i32))
    } else {
        let shift = (-2 * q) as u32;
        // CPython shifts the numerator with arbitrary precision; u128
        // silently truncates the high bits once bit_len(n) + shift > 128
        // (checked_shl only guards the shift amount). Refuse the staged
        // path so the exact candidate path takes over.
        if bit_len(n) + i64::from(shift) > 128 {
            return None;
        }
        let shifted_n = n.checked_shl(shift)?;
        let root = integer_sqrt_of_frac_rto(shifted_n, m);
        Some((root as f64) * 2.0_f64.powi(q as i32))
    }
}

/// Decompose a positive finite f64 as `mant · 2^exp` with mant's trailing
/// zeros stripped (keeps the limb products small).
fn frexp_parts(value: f64) -> (u64, i32) {
    debug_assert!(value.is_finite() && value > 0.0);
    let bits = value.to_bits();
    let exp_field = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1_u64 << 52) - 1);
    let (mant, exp) = if exp_field == 0 {
        // Subnormal: no implicit leading 1; value = frac · 2^-1074.
        (frac, -1074)
    } else {
        ((1_u64 << 52) | frac, exp_field - 1075)
    };
    let tz = mant.trailing_zeros();
    (mant >> tz, exp + tz as i32)
}

/// Exact 128×64 product as a (hi, lo) pair of u128 limbs: `a · b` where
/// `a ≤ 2^108` (a squared 53-bit candidate mantissa, or a squared 54-bit
/// bracket-midpoint mantissa) and `b ≤ 2^64 - 1`. Decomposed as
/// `a = H·2^64 + L`: hi = H·b + carry, lo = L·b (mod 2^64).
fn mul_mantissa_pair(a: u128, b: u64) -> (u128, u128) {
    let h = a >> 64;
    let l = a & u128::from(u64::MAX);
    let hi = h * u128::from(b);
    let lo_full = l * u128::from(b);
    (hi + (lo_full >> 64), lo_full & u128::from(u64::MAX))
}

/// Lexicographic compare of two (hi, lo) limb pairs.
fn cmp_pair(a: (u128, u128), b: (u128, u128)) -> std::cmp::Ordering {
    a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1))
}

/// Shift a (hi, lo) limb pair right by `k` bits, reporting whether any
/// nonzero bit was shifted out (sticky). The pair convention everywhere in
/// this module is `value = hi·2^64 + lo`, so the bit leaving `hi` enters
/// `lo` at bit 63.
fn shr_pair_sticky(mut hi: u128, mut lo: u128, k: u32) -> ((u128, u128), bool) {
    let mut sticky = false;
    for _ in 0..k {
        sticky |= lo & 1 == 1;
        lo = (lo >> 1) | ((hi & 1) << 63);
        hi >>= 1;
    }
    ((hi, lo), sticky)
}

/// Exact ordering of `c2 · 2^e2 · m` against `n` (all positive integers,
/// `c2 ≤ 2^108`, `m ≤ 2^64 - 1`). No limb product overflows u128.
fn cmp_scaled_prod(c2: u128, e2: i32, m: u64, n: u128) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    let product = mul_mantissa_pair(c2, m);
    let n_pair = (n >> 64, n & u128::from(u64::MAX));
    if e2 >= 0 {
        // compare P · 2^e2 vs n ⟺ P vs n / 2^e2 (floor + sticky)
        let k = e2 as u32;
        if k >= 128 {
            // n/2^k == 0 (with sticky when n > 0): P > 0 ⇒ greater,
            // P == 0 ⇒ less iff n > 0.
            return if product == (0, 0) {
                Ordering::Less
            } else {
                Ordering::Greater
            };
        }
        let (q, sticky) = shr_pair_sticky(n_pair.0, n_pair.1, k);
        match cmp_pair(product, q) {
            Ordering::Equal => {
                if sticky {
                    Ordering::Less
                } else {
                    Ordering::Equal
                }
            }
            other => other,
        }
    } else {
        // compare P / 2^k vs n ⟺ shift P down with sticky
        let k = (-e2) as u32;
        let (shifted, sticky) = shr_pair_sticky(product.0, product.1, k.min(255));
        match cmp_pair(shifted, n_pair) {
            Ordering::Equal => {
                if sticky {
                    Ordering::Greater
                } else {
                    Ordering::Equal
                }
            }
            other => other,
        }
    }
}

/// Exact ordering of `c²` against the rational `n / m` for a positive f64
/// `c`: decompose `c = C·2^e` and compare integer products in limb space.
fn cmp_sq_frac(c: f64, n: u128, m: u128) -> std::cmp::Ordering {
    debug_assert!(m > 0 && m <= u128::from(u64::MAX));
    let (mant, exp) = frexp_parts(c);
    let c2 = (mant as u128) * (mant as u128);
    cmp_scaled_prod(c2, 2 * exp, m as u64, n)
}

/// Correctly-rounded `sqrt(n / m)` via f64 candidates, each verified by
/// exact rational comparison. `sqrt(q0)` is within ~1 ulp of the true value,
/// so a short walk always brackets it; the exact comparisons decide the
/// rounding (midpoint ties break to the even mantissa, matching IEEE
/// round-to-nearest-even and therefore CPython's `_float_sqrt_of_frac` at
/// every magnitude).
fn candidate_sqrt(n: u128, m: u128) -> f64 {
    use std::cmp::Ordering;
    if m > u128::from(u64::MAX) {
        // Unreachable for recorder statistics (denominators are obs²); the
        // limb path needs m in u64. Defensive plain-f64 answer.
        return (n as f64 / m as f64).sqrt();
    }
    let s0 = ((n as f64) / (m as f64)).sqrt();
    let mut lo = s0;
    let mut hi = s0;
    let mut steps = 0;
    while cmp_sq_frac(lo, n, m) == Ordering::Greater {
        lo = lo.next_down();
        steps += 1;
        debug_assert!(steps < 16, "candidate walk should be O(1) ulp steps");
    }
    while cmp_sq_frac(hi, n, m) == Ordering::Less {
        hi = hi.next_up();
        steps += 1;
        debug_assert!(steps < 16, "candidate walk should be O(1) ulp steps");
    }
    // Tighten to the ADJACENT bracket. The seed rounds twice (fl(n)/fl(m),
    // then the sqrt), so it can land more than one ulp from the true root
    // and leave `lo`/`hi` with candidates between them; the exact midpoint
    // compare below is only meaningful for an adjacent pair (every
    // non-adjacent bracket answered one ulp high).
    while cmp_sq_frac(lo.next_up(), n, m) != Ordering::Greater {
        lo = lo.next_up();
        steps += 1;
        debug_assert!(steps < 16, "candidate walk should be O(1) ulp steps");
    }
    while cmp_sq_frac(hi.next_down(), n, m) != Ordering::Less {
        hi = hi.next_down();
        steps += 1;
        debug_assert!(steps < 16, "candidate walk should be O(1) ulp steps");
    }
    if lo == hi {
        return lo;
    }
    // A bracket endpoint equal to the root is the correctly rounded result.
    if cmp_sq_frac(lo, n, m) == Ordering::Equal {
        return lo;
    }
    if cmp_sq_frac(hi, n, m) == Ordering::Equal {
        return hi;
    }
    // Exact midpoint compare. The true midpoint of two adjacent f64s is
    // μ = (2·M_lo + 1)·2^(e_lo − 1): a 54-bit mantissa the f64 type CANNOT
    // hold — computing it as `lo + (hi − lo) / 2` rounds the midpoint to
    // the even neighbor and shifts the decision boundary, answering
    // round-to-ODD for every inexact root (refuted:
    // ~50% 1-ulp mismatches vs CPython on counts 513..3000). Compare
    // r ≷ μ limb-exactly via r² ≷ μ² ⟺ n ≷ m·μ²; an exact tie breaks to
    // the even mantissa (CPython's round-to-nearest-even).
    let (m_mu, e_mu) = adjacent_midpoint_54(lo);
    match cmp_scaled_prod(m_mu * m_mu, 2 * e_mu, m as u64, n) {
        Ordering::Less => hi,
        Ordering::Greater => lo,
        Ordering::Equal => {
            if raw_mantissa(lo).is_multiple_of(2) {
                lo
            } else {
                hi
            }
        }
    }
}

/// The exact midpoint of `lo` and its next f64 neighbor as `(M, e)` with
/// `midpoint = M·2^e` and `M = 2·mantissa(lo) + 1` — a 54-bit mantissa the
/// f64 type cannot represent, kept in integer space for exact comparison.
/// Binade crossings need no special case: `lo`'s own mantissa/exponent give
/// the same `(M, e)` whether or not the neighbor shares `lo`'s binade.
fn adjacent_midpoint_54(lo: f64) -> (u128, i32) {
    debug_assert!(lo.is_finite() && lo > 0.0);
    let bits = lo.to_bits();
    let exp_field = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1_u64 << 52) - 1);
    if exp_field == 0 {
        // Subnormal: lo = frac·2^-1074, so the midpoint is (2·frac + 1)·2^-1075.
        (2 * u128::from(frac) + 1, -1075)
    } else {
        // Normal: lo = mant·2^(exp_field − 1075).
        (2 * u128::from((1_u64 << 52) | frac) + 1, exp_field - 1076)
    }
}

/// The raw (unstripped) significand of a positive finite f64: the implicit
/// leading 1 for normals, the bare fraction for subnormals.
fn raw_mantissa(value: f64) -> u64 {
    debug_assert!(value.is_finite() && value > 0.0);
    let bits = value.to_bits();
    let frac = bits & ((1_u64 << 52) - 1);
    if (bits >> 52) & 0x7ff == 0 {
        frac
    } else {
        (1_u64 << 52) | frac
    }
}

/// `statistics.stdev` for integer data: `ss = Σx²·n − (Σx)²` is exact in
/// u128, and the square root of the exact rational `ss / (n−1)` is rounded
/// exactly once via [`float_sqrt_of_frac`] — bit-identical to CPython at
/// every magnitude (the staged path covers small runs; the candidate path
/// proves the rounding limb-exactly past the staging cliff).
fn exact_sample_stdev(values: &[u64]) -> f64 {
    let n = values.len() as u128;
    let sum: u128 = values.iter().map(|v| *v as u128).sum();
    let sum_sq: u128 = values.iter().map(|v| (*v as u128) * (*v as u128)).sum();
    let ss_numerator = sum_sq * n - sum * sum;
    float_sqrt_of_frac(ss_numerator, n * (n - 1))
}

/// Oracle `_quantiles`: min/max/mean/stdev (sample, n-1) + p50/p90/p95/p99.
/// The oracle's `mean` is `statistics.fmean` (math.fsum precision); this is a
/// naive sorted f64 sum — bit-identical while the running sum stays below
/// 2^53 (≈9e15 with 100 terms at 9e13), divergent by ~1 ulp past it
/// (recorded bound — absurd `max_tokens` territory, not mock
/// scale).
fn quantiles(values: &[u64]) -> Option<Value> {
    quantile_map(values).map(Value::Object)
}

/// [`quantiles`] as an insertion-ordered map, so [`stat_block`] can extend it.
fn quantile_map(values: &[u64]) -> Option<serde_json::Map<String, Value>> {
    if values.is_empty() {
        return None;
    }
    let mut sorted: Vec<f64> = values.iter().map(|v| *v as f64).collect();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let mean = sorted.iter().sum::<f64>() / n as f64;
    let (stdev, p50, p90, p95, p99);
    if n == 1 {
        stdev = 0.0;
        p50 = sorted[0];
        p90 = sorted[0];
        p95 = sorted[0];
        p99 = sorted[0];
    } else {
        stdev = exact_sample_stdev(values);
        p50 = inclusive_quantile(&sorted, 50);
        p90 = inclusive_quantile(&sorted, 90);
        p95 = inclusive_quantile(&sorted, 95);
        p99 = inclusive_quantile(&sorted, 99);
    }
    Some(ordered_map(vec![
        ("min", Value::from(sorted[0])),
        ("max", Value::from(sorted[n - 1])),
        ("mean", Value::from(mean)),
        ("stdev", Value::from(stdev)),
        ("p50", Value::from(p50)),
        ("p90", Value::from(p90)),
        ("p95", Value::from(p95)),
        ("p99", Value::from(p99)),
    ]))
}

/// Oracle `_histogram`: equal-width bins, at least `MIN_BINS`, width capped at
/// `MAX_BIN_WIDTH`; the last bin closes on the observed max. `None` for an
/// empty sample, which has no range to bin.
fn histogram(values: &[u64]) -> Option<Value> {
    let (Some(&min), Some(&max)) = (values.iter().min(), values.iter().max()) else {
        return None;
    };
    let (lo, hi) = (min as f64, max as f64);
    if lo == hi {
        return Some(ordered_object(vec![
            ("bin_edges", Value::from(vec![lo, hi])),
            ("counts", Value::from(vec![values.len() as u64])),
        ]));
    }
    let span = hi - lo;
    let num_bins = HISTOGRAM_MIN_BINS.max((span / HISTOGRAM_MAX_BIN_WIDTH).ceil() as usize);
    let width = span / num_bins as f64;
    let mut edges: Vec<f64> = (0..=num_bins).map(|i| lo + i as f64 * width).collect();
    // Pin the last edge exactly to max to avoid float drift (oracle rule).
    if let Some(last) = edges.last_mut() {
        *last = hi;
    }
    let mut counts = vec![0_u64; num_bins];
    for value in values {
        let v = *value as f64;
        // Float-drift guard on the cast, mirrors the oracle.
        let idx = if v >= hi {
            num_bins - 1
        } else {
            (((v - lo) / width) as usize).min(num_bins - 1)
        };
        counts[idx] += 1;
    }
    Some(ordered_object(vec![
        ("bin_edges", Value::from(edges)),
        ("counts", Value::from(counts)),
    ]))
}

/// Oracle `_stat_block`: quantiles + unique_values + histogram.
/// `None` for an empty sample (the summary then reports `null`).
fn stat_block(values: &[u64]) -> Option<Value> {
    let mut block = quantile_map(values)?;
    let histogram = histogram(values)?;
    let unique = values
        .iter()
        .copied()
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    block.insert("unique_values".to_string(), Value::from(unique));
    block.insert("histogram".to_string(), histogram);
    Some(Value::Object(block))
}

/// Python `round(x, 4)`; see [`round_digits`] for the mechanism.
fn round4(value: f64) -> f64 {
    round_digits(value, 4)
}

/// Oracle `_resolve_vocab_size`.
fn resolve_vocab_size(declared: Option<u64>, observed_max: Option<u64>) -> (u64, &'static str) {
    match (declared, observed_max) {
        (Some(size), _) => (size, "tokenizer"),
        (None, Some(max)) => (max + 1, "observed"),
        (None, None) => (0, "observed"),
    }
}

/// Python `str.isprintable()` for token text. The text feeds the `top_tokens`
/// entries in both the stdout summary and the persisted `<path>.summary.json`;
/// a token that is not printable is reported as `<id=N>` in both.
///
/// This calls the workspace's vendored CPython complement. A narrower set would
/// call a bidi control such as U+2066 (LRI) printable and let a hostile token
/// reach the terminal raw.
fn is_printable(text: &str) -> bool {
    !text
        .chars()
        .any(aiperf_core::cpython_compat::is_python_non_printable)
}

/// Oracle `_vocab_distribution`.
fn vocab_distribution(
    stats: &EndpointStats,
    declared_vocab_size: Option<u64>,
    tokenizer: &dyn TextTokenizer,
) -> Value {
    let total: u64 = stats.vocab_counts.values().sum();
    if total == 0 {
        return Value::Null;
    }
    let observed_max = stats.vocab_counts.keys().copied().max().map(u64::from);
    let (vocab_size, source) = resolve_vocab_size(declared_vocab_size, observed_max);

    // Python `Counter.most_common(10)`: count desc, first-seen asc on
    // ties. Collect in first-seen order (`vocab_first_seen` holds each id
    // once, at encounter) and STABLE-sort by count desc — ties keep
    // encounter order, and no per-comparison scan runs (a
    // `position()`-per-tie comparator is O(U²·log U): 43 s at 100k
    // unique ids vs the oracle's 145 ms).
    let mut entries: Vec<(u32, u64)> = stats
        .vocab_first_seen
        .iter()
        .map(|id| (*id, stats.vocab_counts[id]))
        .collect();
    entries.sort_by_key(|entry| std::cmp::Reverse(entry.1));
    let top: Vec<(u32, u64)> = entries.into_iter().take(10).collect();
    let top_10_count: u64 = top.iter().map(|(_, c)| c).sum();
    let top_tokens: Vec<Value> = top
        .iter()
        .map(|(id, count)| {
            // Lossy decoding preserves replacement text for malformed UTF-8;
            // unknown ids (including o200k gaps) and non-printable text retain
            // the oracle's `<id=N>` placeholder.
            let text = tokenizer
                .decode_lossy(&[*id])
                .ok()
                .filter(|t| is_printable(t))
                .unwrap_or_else(|| format!("<id={id}>"));
            ordered_object(vec![
                ("id", Value::from(*id)),
                ("text", Value::from(text)),
                ("count", Value::from(*count)),
            ])
        })
        .collect();

    // f64 addition is non-associative: fold in first-seen order so the sum
    // matches the oracle's Counter iteration exactly (and is deterministic
    // across processes).
    let entropy_bits = stats.vocab_first_seen.iter().fold(0.0_f64, |acc, id| {
        let p = stats.vocab_counts[id] as f64 / total as f64;
        acc - p * p.log2()
    });
    let max_entropy_bits = if vocab_size > 1 {
        (vocab_size as f64).log2()
    } else {
        0.0
    };

    let mut shape = vec![0_u64; SHAPE_BUCKETS];
    if vocab_size > 0 {
        let width = vocab_size as f64 / SHAPE_BUCKETS as f64;
        for (id, count) in &stats.vocab_counts {
            if (*id as u64) >= vocab_size {
                continue;
            }
            let idx = ((*id as f64) / width) as usize;
            shape[idx.min(SHAPE_BUCKETS - 1)] += count;
        }
    }

    let unique_ids = stats.vocab_counts.len() as u64;
    let coverage_pct = if vocab_size > 0 {
        round4(unique_ids as f64 / vocab_size as f64 * 100.0)
    } else {
        0.0
    };

    // First-encounter order, matching the oracle's Counter dict view.
    let mut frequencies = serde_json::Map::new();
    for id in &stats.vocab_first_seen {
        frequencies.insert(id.to_string(), Value::from(stats.vocab_counts[id]));
    }

    ordered_object(vec![
        ("vocab_size", Value::from(vocab_size)),
        ("vocab_size_source", Value::from(source)),
        ("unique_ids", Value::from(unique_ids)),
        ("coverage_pct", Value::from(coverage_pct)),
        ("total_tokens", Value::from(total)),
        (
            "top_10_concentration_pct",
            Value::from(round4(top_10_count as f64 / total as f64 * 100.0)),
        ),
        ("entropy_bits", Value::from(round4(entropy_bits))),
        ("max_entropy_bits", Value::from(round4(max_entropy_bits))),
        ("top_tokens", Value::from(top_tokens)),
        ("shape_80", Value::from(shape.to_vec())),
        ("shape_80_stats", quantiles(&shape).unwrap_or(Value::Null)),
        ("frequencies", Value::Object(frequencies)),
    ])
}

/// Oracle `_build_summary`.
fn build_summary(
    stats: &RecorderStats,
    vocab_size: Option<u64>,
    tokenizer: &dyn TextTokenizer,
) -> Value {
    let mut per_endpoint: Vec<(String, Value)> = Vec::new();
    let mut endpoints: Vec<&String> = stats.per_endpoint.keys().collect();
    endpoints.sort();
    for ep in endpoints {
        let entry = &stats.per_endpoint[ep];
        let reasoning = if entry.reasoning_efforts.is_empty() {
            Value::Null
        } else {
            ordered_object(
                entry
                    .reasoning_efforts
                    .iter()
                    .map(|(k, v)| (k.as_str(), Value::from(*v)))
                    .collect(),
            )
        };
        per_endpoint.push((
            ep.clone(),
            ordered_object(vec![
                ("count", Value::from(entry.isls.len() as u64)),
                ("streamed_count", Value::from(entry.streamed)),
                ("ignore_eos_count", Value::from(entry.ignore_eos)),
                ("reasoning_effort_counts", reasoning),
                ("isl", stat_block(&entry.isls).unwrap_or(Value::Null)),
                (
                    "requested_osl",
                    stat_block(&entry.osls).unwrap_or(Value::Null),
                ),
                (
                    "min_tokens",
                    quantiles(&entry.min_tokens).unwrap_or(Value::Null),
                ),
                (
                    "vocab_distribution",
                    vocab_distribution(entry, vocab_size, tokenizer),
                ),
            ]),
        ));
    }
    ordered_object(vec![
        ("total_requests", Value::from(stats.total)),
        ("per_endpoint", ordered_object(per_endpoint)),
    ])
}

/// Insertion-ordered JSON object (serde_json's `Map` sorts keys without the
/// `preserve_order` feature; the oracle's `orjson` preserves dict order).
fn ordered_object<K: AsRef<str>>(entries: Vec<(K, Value)>) -> Value {
    Value::Object(ordered_map(entries))
}

/// The map behind [`ordered_object`].
fn ordered_map<K: AsRef<str>>(entries: Vec<(K, Value)>) -> serde_json::Map<String, Value> {
    let mut map = serde_json::Map::new();
    for (key, value) in entries {
        map.insert(key.as_ref().to_string(), value);
    }
    map
}

// ---------------------------------------------------------------------------
// stdout rendering (oracle `_print_summary` and helpers)
// ---------------------------------------------------------------------------

fn print_summary(summary: &Value) {
    let total = summary["total_requests"].as_u64().unwrap_or(0);
    println!("\nRequest distribution ({total} requests)");
    println!("{}", "─".repeat(46));
    let has_vocab = summary["per_endpoint"]
        .as_object()
        .map(|eps| eps.values().any(|s| !s["vocab_distribution"].is_null()))
        .unwrap_or(false);
    if has_vocab {
        for line in [
            "  Definitions",
            "    ISL/OSL: input/requested output sequence length in tokens; OSL is the request cap, not generated output.",
            "    Vocab used: unique token IDs observed / tokenizer vocab size.",
            "    top-10 cover: share of prompt tokens from the 10 most common token IDs.",
            "    entropy: token-id diversity; higher means broader prompt vocabulary use.",
            "    top decoded tokens: most frequent token IDs decoded for sanity checks; tokens are not words.",
            "    vocab shape: log-scaled 80-bucket view across token-id space.",
            "    vocab shape stats: mean/percentiles of prompt-token counts per bucket, including empty buckets.",
        ] {
            println!("{line}");
        }
        println!();
    }
    let Some(endpoints) = summary["per_endpoint"].as_object() else {
        return;
    };
    for (ep, stats) in endpoints {
        let count = stats["count"].as_u64().unwrap_or(0);
        println!("  {ep}  n={count}");
        let token_stats = [
            ("ISL", &stats["isl"]),
            ("Requested OSL", &stats["requested_osl"]),
        ];
        let label_width = token_stats.iter().map(|(l, _)| l.len()).max().unwrap_or(0);
        for (label, block) in token_stats {
            if block.is_null() {
                println!("    {label:<label_width$}  n/a");
            } else {
                println!(
                    "    {label:<label_width$}  mean {:7.1}   min {:5.0}   max {:5.0}   p50 {:5.0}   p99 {:5.0}",
                    block["mean"].as_f64().unwrap_or(0.0),
                    block["min"].as_f64().unwrap_or(0.0),
                    block["max"].as_f64().unwrap_or(0.0),
                    block["p50"].as_f64().unwrap_or(0.0),
                    block["p99"].as_f64().unwrap_or(0.0),
                );
            }
        }
        let mut rendered_histogram = false;
        for (label, block) in [
            ("ISL", &stats["isl"]),
            ("Requested OSL", &stats["requested_osl"]),
        ] {
            let Some(hist) = block.get("histogram").filter(|h| !h.is_null()) else {
                continue;
            };
            println!();
            for line in render_histogram(
                label,
                hist,
                stats["count"].as_u64().unwrap_or(0),
                block["unique_values"].as_u64().unwrap_or(0),
            ) {
                println!("{line}");
            }
            rendered_histogram = true;
        }
        let vd = &stats["vocab_distribution"];
        if !vd.is_null() {
            println!();
            if rendered_histogram {
                println!();
            }
            for line in render_vocab_lines(vd) {
                println!("{line}");
            }
        }
        let min_tokens = &stats["min_tokens"];
        if !min_tokens.is_null() {
            println!();
            println!(
                "    min_tokens  mean {:7.1}   p50 {:5.0}",
                min_tokens["mean"].as_f64().unwrap_or(0.0),
                min_tokens["p50"].as_f64().unwrap_or(0.0),
            );
        }
        let ignore_eos = stats["ignore_eos_count"].as_u64().unwrap_or(0);
        if ignore_eos > 0 {
            println!("    ignore_eos=true: {ignore_eos}");
        }
        if let Some(efforts) = stats["reasoning_effort_counts"].as_object() {
            let rendered: Vec<String> = efforts
                .iter()
                .map(|(k, v)| format!("'{k}': {}", v.as_u64().unwrap_or(0)))
                .collect();
            if !rendered.is_empty() {
                println!("    reasoning_effort: {{{}}}", rendered.join(", "));
            }
        }
    }
}

/// Oracle `_render_histogram`: 20-char bars scaled to the tallest bin.
fn render_histogram(metric: &str, hist: &Value, count: u64, unique: u64) -> Vec<String> {
    let edges: Vec<f64> = hist["bin_edges"]
        .as_array()
        .map(|a| a.iter().filter_map(Value::as_f64).collect())
        .unwrap_or_default();
    let counts: Vec<u64> = hist["counts"]
        .as_array()
        .map(|a| a.iter().filter_map(Value::as_u64).collect())
        .unwrap_or_default();
    let num_bins = counts.len();
    let header = format!("    {metric} histogram ({num_bins} bins, n={count}, {unique} unique)");
    if counts.is_empty() {
        return vec![header];
    }
    let max_count = counts.iter().copied().max().unwrap_or(1).max(1);
    let bar_width = 20;
    let label_width = edges
        .iter()
        .map(|e| round_ties_even_int(*e).to_string().len())
        .max()
        .unwrap_or(1);
    let count_width = max_count.to_string().len().max(3);
    let mut lines = vec![header];
    for (i, c) in counts.iter().enumerate() {
        let filled = ((bar_width as u64 * c) as f64 / max_count as f64).round_ties_even() as usize;
        let bar = "█".repeat(filled) + &"░".repeat(bar_width - filled);
        let lo = round_ties_even_int(edges[i]);
        let hi = round_ties_even_int(edges[i + 1]);
        lines.push(format!(
            "      {lo:>label_width$}- {hi:>label_width$}  {c:>count_width$} {bar}"
        ));
    }
    lines
}

/// Python `round(float)` (returns an int, ties to even).
fn round_ties_even_int(value: f64) -> i64 {
    value.round_ties_even() as i64
}

const BLOCK_CHARS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

/// Oracle `_format_tick`: plain under 1000, else rounded thousands + "K".
fn format_tick(value: u64) -> String {
    if value < 1000 {
        value.to_string()
    } else {
        format!("{}K", (value as f64 / 1000.0).round_ties_even() as u64)
    }
}

/// Oracle `_render_vocab_lines`.
fn render_vocab_lines(vd: &Value) -> Vec<String> {
    let vocab_size = vd["vocab_size"].as_u64().unwrap_or(0);
    let unique_ids = vd["unique_ids"].as_u64().unwrap_or(0);
    let coverage = vd["coverage_pct"].as_f64().unwrap_or(0.0);
    let top10 = vd["top_10_concentration_pct"].as_f64().unwrap_or(0.0);
    let entropy = vd["entropy_bits"].as_f64().unwrap_or(0.0);
    let max_entropy = vd["max_entropy_bits"].as_f64().unwrap_or(0.0);
    let headline = format!(
        "    Vocab  used {unique_ids}/{vocab_size} ({coverage:.1}%)  top-10 cover {top10:.0}%  entropy {entropy:.1}/{max_entropy:.1} bits"
    );

    let top_tokens: Vec<String> = vd["top_tokens"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .take(5)
                .map(|entry| {
                    let text = entry["text"].as_str().unwrap_or("");
                    let count = entry["count"].as_u64().unwrap_or(0);
                    if text.starts_with("<id=") && text.ends_with('>') {
                        format!("{text} {count}")
                    } else {
                        format!("\"{text}\" {count}")
                    }
                })
                .collect()
        })
        .unwrap_or_default();
    let top_line = format!("      top decoded tokens: {}", top_tokens.join(", "));

    let shape_header = format!(
        "    vocab shape  (80 buckets over id 0..{}, log-y)",
        vocab_size.saturating_sub(1)
    );
    let shape: Vec<u64> = vd["shape_80"]
        .as_array()
        .map(|a| a.iter().filter_map(Value::as_u64).collect())
        .unwrap_or_default();
    let shape_stats = &vd["shape_80_stats"];
    let stats_line = format!(
        "      bucket tokens mean {:7.1}   p50 {:5.0}   p90 {:5.0}   p95 {:5.0}   p99 {:5.0}",
        shape_stats["mean"].as_f64().unwrap_or(0.0),
        shape_stats["p50"].as_f64().unwrap_or(0.0),
        shape_stats["p90"].as_f64().unwrap_or(0.0),
        shape_stats["p95"].as_f64().unwrap_or(0.0),
        shape_stats["p99"].as_f64().unwrap_or(0.0),
    );

    let max_count = shape.iter().copied().max().unwrap_or(0);
    let sparkline = if max_count == 0 {
        " ".repeat(SHAPE_BUCKETS)
    } else {
        let log_max = (max_count as f64).ln_1p();
        shape
            .iter()
            .map(|count| {
                if *count == 0 {
                    ' '
                } else {
                    let ratio = (*count as f64).ln_1p() / log_max;
                    let idx = ((ratio * 8.0).ceil() as i64 - 1).clamp(0, 7) as usize;
                    BLOCK_CHARS[idx]
                }
            })
            .collect()
    };

    let tick_positions = [
        0_u64,
        vocab_size / 4,
        vocab_size / 2,
        (3 * vocab_size) / 4,
        vocab_size,
    ];
    let columns = [0_usize, 20, 40, 60, 79];
    let mut tick_line: Vec<char> = " ".repeat(80).chars().collect();
    for (col, pos) in columns.iter().zip(tick_positions.iter()) {
        let label = format_tick(*pos);
        let start = (*col).min(80_usize.saturating_sub(label.len()));
        for (i, ch) in label.chars().enumerate() {
            if start + i < 80 {
                tick_line[start + i] = ch;
            }
        }
    }
    let tick_rendered: String = tick_line
        .into_iter()
        .collect::<String>()
        .trim_end()
        .to_string();

    vec![
        headline,
        top_line,
        String::new(),
        shape_header,
        String::new(),
        stats_line,
        String::new(),
        format!("    {sparkline}"),
        format!("    {tick_rendered}"),
    ]
}

// ---------------------------------------------------------------------------
// Request encoding (oracle `_encode_request_prompt_ids` and helpers)
// ---------------------------------------------------------------------------

use crate::models::{Message, Prompt, embedding_inputs};
use crate::tokens::GenRequest;

/// Everything a handler needs to record one request with oracle semantics:
/// prompt ids, the tokenization-mode tag, the stream flag, and the OSL
/// fingerprint.
pub struct PreparedRecording {
    /// Prompt token ids (empty for `unsupported_request`).
    pub ids: Vec<u32>,
    /// The oracle's per-path mode string.
    pub mode: &'static str,
    /// `stream` as the oracle records it (see `_maybe_record_request`).
    pub stream: Option<bool>,
    /// OSL-shaping fields.
    pub fingerprint: OslFingerprint,
    /// Tokenization failed (or hit a special literal the oracle rejects):
    /// the oracle drops the row entirely (`record_request`'s
    /// `except Exception: return`), so the record is skipped downstream
    /// rather than written with a truncated ISL.
    pub failed: bool,
}

impl PreparedRecording {
    /// Encode `texts` with the recorder's tokenizer (plain per-text encode,
    /// no specials); when recording is disabled the ids stay empty and the
    /// record is dropped by the caller's guard anyway.
    pub fn encode(
        recorder: Option<&RequestRecorder>,
        texts: &[&str],
        mode: &'static str,
        stream: Option<bool>,
        fingerprint: OslFingerprint,
    ) -> Self {
        let (ids, failed) = recorder
            .map(|rec| encode_texts(rec.tokenizer().as_ref(), texts))
            .unwrap_or_default();
        Self {
            ids,
            failed,
            mode,
            stream,
            fingerprint,
        }
    }
}

/// Derive the recording for a typed request (oracle dispatch table). This
/// covers every route the build hook serves. The only handler-level
/// overrides are `/v1/responses` — where the oracle records the ORIGINAL
/// request rather than the chat mapping the ctx carries — and the ranking
/// routes, which build no ctx natively. (Image/solido/audio routes record
/// their MAPPED chat through the hook, exactly as the oracle's
/// `make_ctx(mock_req)` does.)
pub fn prepare_recording(
    tokenizer: &dyn TextTokenizer,
    endpoint: &str,
    req: &GenRequest<'_>,
) -> PreparedRecording {
    match req {
        GenRequest::Chat(chat) => {
            // A `nvext_token_data` request's prompt is its `nvext.token_data`
            // array, passed through as `prompt_token_ids` (as for id-array
            // completions prompts); the placeholder messages are not tokenized.
            let (ids, mode, failed) = match chat.token_data() {
                Some(ids) => (ids.to_vec(), "prompt_token_ids", false),
                None => encode_chat(tokenizer, &chat.messages),
            };
            PreparedRecording {
                ids,
                failed,
                mode,
                stream: Some(chat.stream),
                fingerprint: OslFingerprint {
                    max_tokens: chat.max_tokens.map(|v| v as u64),
                    max_completion_tokens: chat.max_completion_tokens.map(|v| v as u64),
                    min_tokens: chat.min_tokens.map(|v| v as u64),
                    ignore_eos: Some(chat.ignore_eos),
                    reasoning_effort: chat.reasoning_effort.as_ref().map(|e| {
                        serde_json::to_string(e)
                            .unwrap_or_default()
                            .trim_matches('"')
                            .to_string()
                    }),
                },
            }
        }
        GenRequest::Messages(messages) => {
            // The oracle's encoder has no Anthropic arm: `[], "unsupported_request"`.
            PreparedRecording {
                ids: Vec::new(),
                failed: false,
                mode: "unsupported_request",
                stream: Some(messages.stream),
                fingerprint: OslFingerprint::default(),
            }
        }
        GenRequest::Completion(completion) => {
            let (ids, mode, failed) = encode_completion_prompt(tokenizer, &completion.prompt);
            PreparedRecording {
                ids,
                failed,
                mode,
                stream: Some(completion.stream),
                fingerprint: OslFingerprint {
                    max_tokens: completion.max_tokens.map(|v| v as u64),
                    max_completion_tokens: None,
                    min_tokens: completion.min_tokens.map(|v| v as u64),
                    ignore_eos: Some(completion.ignore_eos),
                    reasoning_effort: completion.reasoning_effort.as_ref().map(|e| {
                        serde_json::to_string(e)
                            .unwrap_or_default()
                            .trim_matches('"')
                            .to_string()
                    }),
                },
            }
        }
        GenRequest::TGI(tgi) => {
            let (ids, failed) = encode_texts(tokenizer, &[tgi.prompt_text()]);
            PreparedRecording {
                ids,
                failed,
                mode: "tokenizer_call",
                // TGI has no `stream` field; the oracle forces true on
                // `/generate_stream` and null on `/generate`.
                stream: (endpoint == "/generate_stream").then_some(true),
                fingerprint: OslFingerprint {
                    max_tokens: tgi.max_tokens().map(|v| v as u64),
                    max_completion_tokens: None,
                    min_tokens: tgi.min_tokens.map(|v| v as u64),
                    ignore_eos: Some(tgi.ignore_eos),
                    reasoning_effort: None,
                },
            }
        }
        GenRequest::Embedding(embedding) => {
            // Oracle dispatches embeddings through `_encode_texts_with_tokenizer_call`.
            let (ids, failed) = encode_texts(tokenizer, &embedding_inputs(embedding));
            PreparedRecording {
                ids,
                failed,
                mode: "tokenizer_call",
                stream: None,
                fingerprint: OslFingerprint::default(),
            }
        }
        GenRequest::ChatEmbedding(chat_embedding) => {
            // The oracle types this route as ChatCompletionRequest; the native
            // model lacks the OSL fields, so they record as null.
            let (ids, mode, failed) = encode_chat(tokenizer, &chat_embedding.messages);
            PreparedRecording {
                ids,
                failed,
                mode,
                stream: None,
                fingerprint: OslFingerprint::default(),
            }
        }
        GenRequest::ImageGeneration(image) => {
            let (ids, failed) = encode_texts(tokenizer, std::slice::from_ref(&image.prompt));
            PreparedRecording {
                ids,
                failed,
                mode: "encode_without_special_tokens",
                stream: Some(image.stream),
                fingerprint: OslFingerprint::default(),
            }
        }
        GenRequest::SolidoRAG(solido) => {
            let (ids, failed) = encode_texts(
                tokenizer,
                &solido.query.iter().map(String::as_str).collect::<Vec<_>>(),
            );
            PreparedRecording {
                ids,
                failed,
                mode: "encode_without_special_tokens",
                stream: None,
                fingerprint: OslFingerprint::default(),
            }
        }
        GenRequest::Ranking(ranking) => {
            let (ids, failed) = encode_texts(
                tokenizer,
                &ranking_texts(ranking.query_text(), &ranking.passage_texts()),
            );
            PreparedRecording {
                ids,
                failed,
                mode: "encode_without_special_tokens",
                stream: None,
                fingerprint: OslFingerprint::default(),
            }
        }
        GenRequest::HFTEIRerank(rerank) => {
            let (ids, failed) = encode_texts(
                tokenizer,
                &ranking_texts(rerank.query_text(), &rerank.passage_texts()),
            );
            PreparedRecording {
                ids,
                failed,
                mode: "encode_without_special_tokens",
                stream: None,
                fingerprint: OslFingerprint::default(),
            }
        }
        GenRequest::CohereRerank(rerank) => {
            let (ids, failed) = encode_texts(
                tokenizer,
                &ranking_texts(rerank.query_text(), &rerank.passage_texts()),
            );
            PreparedRecording {
                ids,
                failed,
                mode: "encode_without_special_tokens",
                stream: None,
                fingerprint: OslFingerprint::default(),
            }
        }
        // Native-only routes; the endpoint allow-list keeps these from
        // reaching the recorder, so the dispatch is exhaustive-defensive.
        GenRequest::OllamaEmbed(_)
        | GenRequest::OllamaEmbeddings(_)
        | GenRequest::ImageRetrieval(_) => PreparedRecording {
            ids: Vec::new(),
            failed: false,
            mode: "unsupported_request",
            stream: None,
            fingerprint: OslFingerprint::default(),
        },
    }
}

fn ranking_texts<'a>(query: &'a str, passages: &[&'a str]) -> Vec<&'a str> {
    let mut texts = Vec::with_capacity(passages.len() + 1);
    texts.push(query);
    texts.extend_from_slice(passages);
    texts
}

/// Per-text encode and concatenate, mirroring the oracle's two text paths.
/// Returns `(ids, failed)`: a tokenizer error fails the record rather than
/// writing a truncated ISL. Literal special tokens in prompt text are
/// RECORDED: the oracle's real adapter path (`_TiktokenAdapter.encode`
/// with `allowed_special="all"`) does not raise on them.
fn encode_texts(tokenizer: &dyn TextTokenizer, texts: &[impl AsRef<str>]) -> (Vec<u32>, bool) {
    let mut ids = Vec::new();
    for text in texts {
        match tokenizer.encode(text.as_ref()) {
            Ok(encoded) => ids.extend(encoded),
            Err(error) => {
                tracing::warn!(error = %error, "request recorder tokenization failed; row dropped");
                return (ids, true);
            }
        }
    }
    (ids, false)
}

/// Oracle `_encode_completion_prompt_ids`: id arrays pass through as
/// `prompt_token_ids`; text forms encode via the tokenizer call.
fn encode_completion_prompt(
    tokenizer: &dyn TextTokenizer,
    prompt: &Prompt,
) -> (Vec<u32>, &'static str, bool) {
    match prompt {
        Prompt::IntegerArray(ids) => (ids.clone(), "prompt_token_ids", false),
        Prompt::ArrayOfIntegerArray(nested) => (
            nested.iter().flatten().copied().collect(),
            "prompt_token_ids",
            false,
        ),
        Prompt::String(text) => {
            let (ids, failed) = encode_texts(tokenizer, &[text]);
            (ids, "tokenizer_call", failed)
        }
        Prompt::StringArray(texts) => {
            let (ids, failed) = encode_texts(tokenizer, texts);
            (ids, "tokenizer_call", failed)
        }
    }
}

/// Oracle `_encode_chat_prompt_ids`: chat-template when the tokenizer owns
/// one, role-preserving `<|im_start|>` fallback otherwise.
fn encode_chat(
    tokenizer: &dyn TextTokenizer,
    messages: &[Message],
) -> (Vec<u32>, &'static str, bool) {
    let values: Vec<Value> = messages.iter().map(message_to_template_value).collect();
    // The oracle defaults `add_generation_prompt` to true when the request
    // omits it; the native model has no such field, so always true.
    match tokenizer.apply_chat_template(&values, true) {
        Ok(Some(ids)) => (ids, "chat_template", false),
        _ => {
            let rendered = render_chat_template_fallback(&values, true);
            let (ids, failed) = encode_texts(tokenizer, &[rendered]);
            (ids, "chat_template_fallback", failed)
        }
    }
}

/// Oracle `_message_to_dict` + content normalization: role, text-normalized
/// content, and the optional tool-call fields (skip-when-absent).
fn message_to_template_value(message: &Message) -> Value {
    let mut map = serde_json::Map::new();
    map.insert("role".to_string(), Value::from(message.role.clone()));
    map.insert(
        "content".to_string(),
        Value::from(content_to_text(&message.content)),
    );
    if let Some(tool_calls) = &message.tool_calls {
        map.insert("tool_calls".to_string(), tool_calls.clone());
    }
    if let Some(tool_call_id) = &message.tool_call_id {
        map.insert(
            "tool_call_id".to_string(),
            Value::from(tool_call_id.clone()),
        );
    }
    Value::Object(map)
}

/// Oracle `_content_to_text`: text parts joined; media parts become
/// `<image>`/`<audio>`/`<video>` placeholders; anything else stringifies.
fn content_to_text(content: &Value) -> String {
    match content {
        Value::String(text) => text.clone(),
        Value::Array(items) => {
            let mut out = String::new();
            for item in items {
                let Some(object) = item.as_object() else {
                    out.push_str(&value_str(item));
                    continue;
                };
                let item_type = object.get("type").and_then(Value::as_str).unwrap_or("");
                if item_type == "text" {
                    out.push_str(object.get("text").and_then(Value::as_str).unwrap_or(""));
                } else if item_type.contains("image") {
                    out.push_str("<image>");
                } else if item_type.contains("audio") {
                    out.push_str("<audio>");
                } else if item_type.contains("video") {
                    out.push_str("<video>");
                }
            }
            out
        }
        Value::Null => String::new(),
        other => value_str(other),
    }
}

/// Oracle `_render_chat_template_fallback` verbatim.
fn render_chat_template_fallback(messages: &[Value], add_generation_prompt: bool) -> String {
    let mut rendered: Vec<String> = Vec::new();
    for message in messages {
        let role = message["role"].as_str().unwrap_or("user");
        let content = message["content"].as_str().unwrap_or("");
        rendered.push(format!("<|im_start|>{role}\n{content}<|im_end|>"));
    }
    if add_generation_prompt {
        rendered.push("<|im_start|>assistant\n".to_string());
    }
    rendered.join("\n")
}

/// Prepare via the recorder's own tokenizer (the `build()` hook entry point).
pub fn prepare_recorder(
    recorder: &RequestRecorder,
    endpoint: &str,
    req: &GenRequest<'_>,
) -> PreparedRecording {
    prepare_recording(recorder.tokenizer().as_ref(), endpoint, req)
}

impl RequestRecorder {
    /// Append one fully-prepared record (shared by the build hook and the
    /// per-route override call sites).
    pub fn record_prepared(
        &self,
        endpoint: &str,
        request_id: &str,
        model: &str,
        prepared: PreparedRecording,
    ) {
        if prepared.failed {
            // Oracle parity: a failed tokenization drops the row entirely.
            return;
        }
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        self.record_ids(
            ts,
            endpoint,
            request_id,
            model,
            &prepared.ids,
            prepared.mode,
            prepared.stream,
            &prepared.fingerprint,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::model::exchange::TokenizerResult;

    #[test]
    fn inclusive_quantiles_match_python_statistics() {
        // statistics.quantiles([1..=10], n=100, method="inclusive"): p50=5.5,
        // p90=9.1, p95=9.55, p99=9.91 (CPython 3.12).
        let values: Vec<u64> = (1..=10).collect();
        let mut sorted: Vec<f64> = values.iter().map(|v| *v as f64).collect();
        sorted.sort_by(f64::total_cmp);
        assert_eq!(inclusive_quantile(&sorted, 50), 5.5);
        assert!((inclusive_quantile(&sorted, 90) - 9.1).abs() < 1e-9);
        assert!((inclusive_quantile(&sorted, 95) - 9.55).abs() < 1e-9);
        assert!((inclusive_quantile(&sorted, 99) - 9.91).abs() < 1e-9);
    }

    /// The top-tokens line must use CPython `str.isprintable()` semantics.
    /// U+2066 (LRI, a bidi isolate) is Cf and non-printable there, so it must
    /// not reach the stdout line raw.
    #[test]
    fn is_printable_matches_cpython_isprintable() {
        for printable in ["hello", "模型", "🚀", "a b", "e\u{301}"] {
            assert!(
                is_printable(printable),
                "{printable:?} is printable in CPython"
            );
        }
        for non_printable in [
            "a\u{2066}b", // LRI: Cf, missed by a hand-picked range list
            "a\u{202e}b", // RLO: Cf
            "a\u{2028}b", // Zl
            "a\u{2029}b", // Zp
            "a\u{200b}b", // ZWSP: Cf
            "a\u{feff}b", // BOM: Cf
            "a\nb",       // Cc
            "a\tb",       // Cc
            "a\u{00a0}b", // NBSP: Zs other than U+0020
        ] {
            assert!(
                !is_printable(non_printable),
                "{non_printable:?} must not be printable"
            );
        }
    }

    #[test]
    fn histogram_rules_match_the_oracle() {
        // Equal values collapse to a single closed bin.
        assert!(histogram(&[]).is_none());
        assert!(stat_block(&[]).is_none());
        let h = histogram(&[7, 7, 7]).unwrap();
        assert_eq!(h["bin_edges"], serde_json::json!([7.0, 7.0]));
        assert_eq!(h["counts"], serde_json::json!([3]));
        // Narrow spans floor at MIN_BINS; the last bin closes on the max.
        let h = histogram(&[0, 1, 2, 3, 4]).unwrap();
        assert_eq!(h["bin_edges"].as_array().unwrap().len(), 11);
        assert_eq!(
            h["bin_edges"].as_array().unwrap()[10],
            serde_json::json!(4.0)
        );
        let counts: Vec<u64> = h["counts"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(Value::as_u64)
            .collect();
        assert_eq!(counts.iter().sum::<u64>(), 5);
        assert_eq!(counts[0], 1);
        // The observed max closes the final bin (index num_bins - 1).
        assert_eq!(counts[9], 1);
    }

    #[test]
    fn round4_matches_python_round() {
        // CPython round(0.12345, 4) == 0.1235: the binary64 value sits above
        // the decimal tie, and both implementations round correctly.
        assert_eq!(round4(0.12345), 0.1235);
        assert_eq!(round4(2.675), 2.675);
        assert_eq!(round4(100.0), 100.0);
    }

    #[test]
    fn candidate_sqrt_rounds_to_nearest_even_not_odd() {
        // Constructed pair: the true root of (2^53+1)/2^53 lies
        // between the even neighbor 1.0 and the bracket midpoint, so
        // CPython `_float_sqrt_of_frac` (RNE) returns 1.0. The f64-midpoint
        // comparison returned the odd neighbor 1.0000000000000002.
        assert_eq!(
            candidate_sqrt((1 << 53) + 1, 1 << 53).to_bits(),
            1.0_f64.to_bits()
        );
    }

    #[test]
    fn candidate_sqrt_exact_midpoint_tie_breaks_even() {
        // The root IS the bracket midpoint: n/m = ((2^53+1)·2^-31)^2, so
        // sqrt(n/m) = 2^22 + 2^-31 — exactly between 2^22 (even mantissa)
        // and 2^22 + 2^-30 (odd). Round-half-even must pick 2^22. (m is
        // 2^62, inside the u64 limb bound; an m > u64::MAX variant would
        // only exercise the defensive f64 path and prove nothing.)
        let n: u128 = (1_u128 << 106) + (1_u128 << 54) + 1;
        assert_eq!(
            candidate_sqrt(n, 1_u128 << 62).to_bits(),
            4_194_304.0_f64.to_bits()
        );
    }

    #[test]
    fn candidate_sqrt_tightens_a_non_adjacent_bracket() {
        // The f64 seed (fl(fl(n)/fl(m)) rounded twice) can land
        // MORE than one ulp from the true root; the walk then brackets a
        // non-adjacent pair and the midpoint of (lo, lo.next_up()) decides
        // between the wrong two candidates — every such case returned 1 ulp
        // HIGH. CPython `_float_sqrt_of_frac` on this pair = bits
        // 0x423fd31b58a6bddd; the un-tightened walk returned ...bdde.
        let n: u128 = 5_605_332_390_846_560_204_471_196_074_081;
        let m: u128 = 300_023_144;
        assert_eq!(
            candidate_sqrt(n, m).to_bits(),
            136_685_770_918.741_65_f64.to_bits()
        );
    }

    /// A tokenizer that fails loudly if it is ever asked to encode: a
    /// token-in chat request must take its prompt from `nvext.token_data`
    /// without tokenizing the placeholder messages.
    struct PanicTokenizer;

    impl TextTokenizer for PanicTokenizer {
        fn encode(&self, _text: &str) -> TokenizerResult<Vec<u32>> {
            panic!("token-in chat must not tokenize its placeholder messages");
        }

        fn decode(&self, _ids: &[u32]) -> TokenizerResult<String> {
            Ok(String::new())
        }

        fn bos_token_id(&self) -> Option<u32> {
            None
        }

        fn eos_token_id(&self) -> Option<u32> {
            None
        }

        fn name(&self) -> &str {
            "panic"
        }
    }

    #[test]
    fn nvext_token_data_records_the_token_ids_as_prompt_token_ids() {
        use crate::models::ChatCompletionRequest;
        let req: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "shape replay"}],
            "nvext": {"token_data": [11, 22, 33, 44, 55]},
        }))
        .unwrap();
        let req_gen = GenRequest::Chat(&req);
        let prepared = prepare_recording(&PanicTokenizer, "/v1/chat/completions", &req_gen);
        assert_eq!(prepared.ids, vec![11, 22, 33, 44, 55]);
        assert_eq!(prepared.mode, "prompt_token_ids");
        assert!(!prepared.failed);
    }
}
