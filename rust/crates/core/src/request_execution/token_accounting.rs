// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Post-response or failed-preparation client token accounting shared by sinks.
//!
//! Successful requests are never tokenized between credit issue and the first
//! request byte: a request carries only its dataset-authored input length, and
//! client-side ISL is derived here after the response from the exact wire body.
//! A failed preparation can instead account its canonical attempted payload
//! after failure; that count does not imply any request reached the wire.
//! This mirrors Python's
//! `InferenceResultParser.compute_input_token_count`, which tokenizes
//! `request_info.payload_bytes` during record processing.

use std::borrow::Cow;
use std::cell::{OnceCell, RefCell};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Weak};
use std::time::SystemTime;

use crate::clock::Clock;
use crate::endpoints::models::ExtractedPayload;
use crate::model::exchange::PreparedChatTemplate;
use crate::model::exchange::TextTokenizer;
use crate::model::exchange::TokenizerResult;
use crate::model::exchange::measure::ModelResponseMetadata;
use crate::model::exchange::transport::body_views::PinnedBody;
use crate::model::exchange::transport::body_views::WireBody;
use bytes::Buf;
use uuid::Uuid;

#[cfg(all(test, feature = "test-util"))]
use crate::model::exchange::dispatch::ReplayTerminalStatus;
use crate::model::exchange::dispatch::RequestObserver;

use crate::tokenizers::tokenize_pool::Offloaded;

use {
    crate::request_execution::reduce::VisibleTokenCounts,
    crate::request_execution::reduce::visible_token_counts,
};

/// The canonical input of a sent request or a failed preparation.
///
/// Implementations extract lazily so a policy that never reads the sent body
/// (authored counts) pays no decode.
pub trait SentRequestInputs {
    /// Endpoint-extracted inputs of the exact sent request, or `None` when the
    /// body is absent or not a JSON object.
    fn extracted(&self) -> Option<Cow<'_, ExtractedPayload>>;

    /// Template result frozen by deep report extraction before its recursive
    /// message tree was destroyed. A present unavailable/error result must not
    /// trigger another render on a smaller stack.
    fn prepared_chat_template(&self) -> Option<&TokenizerResult<Option<PreparedChatTemplate>>> {
        None
    }

    /// Render instant captured as scalar metadata before deferred processing.
    /// Reading it never calls a tokenizer or renders a template.
    fn template_instant(&self) -> Option<SystemTime> {
        None
    }
}

enum CanonicalJson<'a> {
    Contiguous(&'a [u8]),
    Views(&'a PinnedBody),
}

/// Sent-request inputs decoded from a canonical JSON wire body.
///
/// The body is decoded and walked at most once, on first use, and the result
/// is shared by every post-response consumer (input tokens, media counts),
/// like Python's single `payload_bytes` decode per record.
type SharedExtractor<'a> =
    std::sync::Arc<dyn Fn(&serde_json::Value) -> ExtractedPayload + Send + Sync + 'a>;
type PrepareTemplate<'a> = std::sync::Arc<
    dyn Fn(&ExtractedPayload) -> TokenizerResult<Option<PreparedChatTemplate>> + Send + Sync + 'a,
>;

enum SentExtractor<'a, F> {
    Inline(F),
    Shared(SharedExtractor<'a>),
}

pub struct JsonSentRequest<'a, F>
where
    F: Fn(&serde_json::Value) -> ExtractedPayload,
{
    body: CanonicalJson<'a>,
    extract: SentExtractor<'a, F>,
    extracted: OnceCell<Option<ExtractedPayload>>,
    chat_template: OnceCell<std::sync::Arc<TokenizerResult<Option<PreparedChatTemplate>>>>,
    prepare_template: Option<PrepareTemplate<'a>>,
    template_instant: Option<SystemTime>,
    deep: DeepJson,
}

impl<'a, F> JsonSentRequest<'a, F>
where
    F: Fn(&serde_json::Value) -> ExtractedPayload,
{
    /// Describe `body` through the endpoint extractor `extract`.
    pub const fn new(body: &'a [u8], extract: F) -> Self {
        Self {
            body: CanonicalJson::Contiguous(body),
            extract: SentExtractor::Inline(extract),
            extracted: OnceCell::new(),
            chat_template: OnceCell::new(),
            prepare_template: None,
            template_instant: None,
            deep: DeepJson::Reject,
        }
    }

    /// Borrow pinned wire slices without first copying their complete JSON body.
    pub fn from_wire(body: &'a WireBody, extract: F) -> Self {
        Self {
            body: match body {
                WireBody::Contiguous(bytes) => CanonicalJson::Contiguous(bytes),
                WireBody::Views(body) => CanonicalJson::Views(body),
            },
            extract: SentExtractor::Inline(extract),
            extracted: OnceCell::new(),
            chat_template: OnceCell::new(),
            prepare_template: None,
            template_instant: None,
            deep: DeepJson::Reject,
        }
    }

    fn decode_shallow(&self) -> Option<serde_json::Value> {
        match &self.body {
            CanonicalJson::Contiguous(bytes) => serde_json::from_slice(bytes).ok(),
            CanonicalJson::Views(body) => serde_json::from_reader((*body).clone().reader()).ok(),
        }
    }

    fn extract_inline(&self, body: &serde_json::Value) -> ExtractedPayload {
        match &self.extract {
            SentExtractor::Inline(extract) => extract(body),
            SentExtractor::Shared(extract) => extract(body),
        }
    }
}

impl<'a> JsonSentRequest<'a, fn(&serde_json::Value) -> ExtractedPayload> {
    /// Use a thread-safe extractor for both contiguous and pinned deep bodies.
    /// Deep parse, endpoint extraction, retained-value cloning, and destruction
    /// all execute on one bounded large-stack worker.
    pub fn new_shared(
        body: &'a [u8],
        extract: SharedExtractor<'a>,
        prepare_template: PrepareTemplate<'a>,
    ) -> Self {
        Self {
            body: CanonicalJson::Contiguous(body),
            extract: SentExtractor::Shared(extract),
            extracted: OnceCell::new(),
            chat_template: OnceCell::new(),
            prepare_template: Some(prepare_template),
            template_instant: None,
            deep: DeepJson::Allow,
        }
    }

    /// Pinned-view counterpart of [`new_shared`](Self::new_shared).
    pub fn from_wire_shared(
        body: &'a WireBody,
        extract: SharedExtractor<'a>,
        prepare_template: PrepareTemplate<'a>,
    ) -> Self {
        Self {
            body: match body {
                WireBody::Contiguous(bytes) => CanonicalJson::Contiguous(bytes),
                WireBody::Views(body) => CanonicalJson::Views(body),
            },
            extract: SentExtractor::Shared(extract),
            extracted: OnceCell::new(),
            chat_template: OnceCell::new(),
            prepare_template: Some(prepare_template),
            template_instant: None,
            deep: DeepJson::Allow,
        }
    }
}

impl<F> SentRequestInputs for JsonSentRequest<'_, F>
where
    F: Fn(&serde_json::Value) -> ExtractedPayload,
{
    fn extracted(&self) -> Option<Cow<'_, ExtractedPayload>> {
        self.extracted
            .get_or_init(|| {
                if let Some(body) = self.decode_shallow() {
                    return body.is_object().then(|| self.extract_inline(&body));
                }
                if self.deep == DeepJson::Reject {
                    return None;
                }
                let depth = match &self.body {
                    CanonicalJson::Contiguous(bytes) => sent_json_depth(bytes),
                    CanonicalJson::Views(body) => sent_json_depth_buf((*body).clone()),
                };
                if !(128..=1024).contains(&depth) {
                    return None;
                }
                let SentExtractor::Shared(extract) = &self.extract else {
                    // The original parser rejected this body too. Never perform
                    // recursive extraction on a non-thread-safe inline closure.
                    return None;
                };
                let encoded = match &self.body {
                    CanonicalJson::Contiguous(bytes) => bytes.to_vec(),
                    CanonicalJson::Views(body) => {
                        let mut encoded = Vec::new();
                        std::io::Read::read_to_end(&mut (*body).clone().reader(), &mut encoded)
                            .ok()?;
                        encoded
                    }
                };
                let (extracted, chat_template) =
                    deep_extract_shared(encoded, extract.clone(), self.prepare_template.clone())?;
                let _ = self.chat_template.set(chat_template);
                Some(extracted)
            })
            .as_ref()
            .map(Cow::Borrowed)
    }

    fn prepared_chat_template(&self) -> Option<&TokenizerResult<Option<PreparedChatTemplate>>> {
        self.chat_template.get().map(std::sync::Arc::as_ref)
    }

    fn template_instant(&self) -> Option<SystemTime> {
        self.template_instant
    }
}

/// Count nested containers without allocating or recursing. String contents and
/// escapes are skipped; the parser remains the syntax authority.
fn sent_json_depth(encoded: &[u8]) -> usize {
    let mut scan = SentJsonDepth::default();
    scan.update(encoded);
    scan.max_depth
}

fn sent_json_depth_buf(mut encoded: impl bytes::Buf) -> usize {
    let mut scan = SentJsonDepth::default();
    while encoded.has_remaining() {
        let chunk = encoded.chunk();
        scan.update(chunk);
        encoded.advance(chunk.len());
    }
    scan.max_depth
}

#[derive(Default)]
struct SentJsonDepth {
    depth: usize,
    max_depth: usize,
    in_string: bool,
    escaped: bool,
}

impl SentJsonDepth {
    fn update(&mut self, encoded: &[u8]) {
        for &byte in encoded {
            if self.in_string {
                if self.escaped {
                    self.escaped = false;
                } else if byte == b'\\' {
                    self.escaped = true;
                } else if byte == b'"' {
                    self.in_string = false;
                }
                continue;
            }
            match byte {
                b'"' => self.in_string = true,
                b'{' | b'[' => {
                    self.depth += 1;
                    self.max_depth = self.max_depth.max(self.depth);
                }
                b'}' | b']' => self.depth = self.depth.saturating_sub(1),
                _ => {}
            }
        }
    }
}

/// Parse, extract, and destroy a deep sent body on one bounded large-stack
/// worker. Only the shallow owned extraction result crosses back to the caller.
fn deep_extract_shared<'a>(
    encoded: Vec<u8>,
    extract: std::sync::Arc<dyn Fn(&serde_json::Value) -> ExtractedPayload + Send + Sync + 'a>,
    prepare_template: Option<PrepareTemplate<'a>>,
) -> Option<(
    ExtractedPayload,
    std::sync::Arc<TokenizerResult<Option<PreparedChatTemplate>>>,
)> {
    std::thread::scope(|scope| {
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn_scoped(scope, || {
                let mut deserializer = serde_json::Deserializer::from_slice(&encoded);
                deserializer.disable_recursion_limit();
                let body =
                    <serde_json::Value as serde::Deserialize>::deserialize(&mut deserializer)
                        .ok()?;
                deserializer.end().ok()?;
                if !body.is_object() {
                    return None;
                }
                let mut extracted = extract(&body);
                let chat_template = prepare_template
                    .as_ref()
                    .map_or(Ok(None), |prepare| prepare(&extracted));
                // The template and text ledgers now own every needed scalar.
                // Destroy the deep message tree here, not on the reactor stack.
                extracted.messages = None;
                Some((extracted, std::sync::Arc::new(chat_template)))
            })
            .ok()?
            .join()
            .ok()?
    })
}

/// Sent-request inputs an endpoint reported while encoding a non-JSON body
/// (gRPC protobuf operations).
pub struct ReportedSentRequest<'a>(pub &'a ExtractedPayload);

impl SentRequestInputs for ReportedSentRequest<'_> {
    fn extracted(&self) -> Option<Cow<'_, ExtractedPayload>> {
        Some(Cow::Borrowed(self.0))
    }
}

/// Policy deriving one sent request's client-side input token count.
pub trait InputTokenCounter: Send + Sync {
    /// Count the input tokens of `sent`. `authored_input_tokens` is the length
    /// the dataset authored for the request at build time. `None` means the
    /// count is unavailable and the record carries no client ISL.
    fn count_sent_input_tokens(
        &self,
        uuid: Uuid,
        sent: &dyn SentRequestInputs,
        authored_input_tokens: usize,
    ) -> Option<usize>;

    /// Immutable setup metadata: whether the count reads `sent` at all.
    /// A policy that never does retains only its authored scalar, not a body
    /// owner, and skips decoding and copying that body.
    fn needs_sent_inputs(&self) -> bool {
        true
    }

    /// Whether deep report extraction must consume chat `messages` before
    /// destroying the recursive tree on its bounded large-stack worker.
    /// A frozen template result lets ordinary counting avoid that tree.
    fn needs_chat_messages(&self) -> bool {
        true
    }

    /// Whether the count tokenizes through a tokenizer that blocks on I/O, so
    /// it must never run on a worker reactor however short the input.
    fn has_blocking_io(&self) -> bool {
        false
    }

    /// Whether pending work captures a wall-clock render instant. This is
    /// immutable policy metadata, never a per-request tokenizer query.
    fn reads_template_instant(&self) -> bool {
        true
    }

    /// Build owned template inputs during report resolution, never dispatch.
    fn prepare_chat_template(
        &self,
        _extracted: &ExtractedPayload,
        _captured_at: Option<SystemTime>,
    ) -> Option<TokenizerResult<Option<PreparedChatTemplate>>> {
        None
    }
}

/// Sent-request inputs already extracted into an owned payload, so a count can
/// move to the tokenize pool without borrowing the sink's sent body.
struct OwnedSentRequest {
    extracted: Option<ExtractedPayload>,
    template_instant: Option<SystemTime>,
}

impl SentRequestInputs for OwnedSentRequest {
    fn extracted(&self) -> Option<Cow<'_, ExtractedPayload>> {
        self.extracted.as_ref().map(Cow::Borrowed)
    }

    fn template_instant(&self) -> Option<SystemTime> {
        self.template_instant
    }
}

/// Input-count policy that reports the dataset-authored length unchanged.
///
/// Correct only where the authored length is already the exact wire count,
/// such as a recorded replay's own per-node input length.
#[derive(Debug, Default)]
pub struct AuthoredInputTokenCounter;

impl InputTokenCounter for AuthoredInputTokenCounter {
    fn count_sent_input_tokens(
        &self,
        _uuid: Uuid,
        _sent: &dyn SentRequestInputs,
        authored_input_tokens: usize,
    ) -> Option<usize> {
        Some(authored_input_tokens)
    }

    fn needs_sent_inputs(&self) -> bool {
        false
    }

    fn needs_chat_messages(&self) -> bool {
        false
    }

    fn reads_template_instant(&self) -> bool {
        false
    }
}

// The cache belongs to each accounting OS thread, not the issuance path.
// Weak identities keep the tokenizer's Arc allocation reserved against address
// reuse, but not its value or resources alive after the final strong owner drops.
// Exact keys avoid hash-collision authority.
const INPUT_CACHE_ENTRIES: usize = 4096;
const INPUT_CACHE_BYTES: usize = 32 * 1024 * 1024;
const INPUT_CACHE_PROCESS_BYTES: usize = 64 * 1024 * 1024;
const INPUT_CACHE_KEY_BYTES: usize = 64 * 1024;
const INPUT_GHOST_ENTRIES: usize = 64 * 1024;
const INPUT_DEAD_SWEEP_ADMISSIONS: usize = 64;
#[cfg(not(test))]
static INPUT_CACHE_LIVE_BYTES: AtomicUsize = AtomicUsize::new(0);
static INPUT_CACHE_THREADS: AtomicUsize = AtomicUsize::new(0);

/// Timing-free access to the production TLS registration owner for integration proof.
#[doc(hidden)]
pub struct InputCacheRegistrationProbe;

impl InputCacheRegistrationProbe {
    /// Initialize the calling OS thread's production input-count cache.
    pub fn initialize_current_thread() {
        INPUT_COUNTS.with(|_| ());
    }

    /// Observe the process-wide number of registered input-count caches.
    pub fn live_threads() -> usize {
        INPUT_CACHE_THREADS.load(Ordering::Relaxed)
    }
}

fn reserve_input_bytes(used: &AtomicUsize, bytes: usize) -> bool {
    // An explicit compare-exchange loop: `AtomicUsize::fetch_update` is
    // deprecated on newer toolchains (denied as a warning in CI), and its
    // replacement does not exist on older ones; the workspace pins no toolchain.
    let mut current = used.load(Ordering::Relaxed);
    loop {
        let Some(next) = current
            .checked_add(bytes)
            .filter(|next| *next <= INPUT_CACHE_PROCESS_BYTES)
        else {
            return false;
        };
        match used.compare_exchange_weak(current, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return true,
            Err(actual) => current = actual,
        }
    }
}

#[derive(Clone, Copy, Hash, PartialEq, Eq, PartialOrd, Ord)]
struct InputCountIdentity {
    tokenizer: usize,
    apply_chat_template: bool,
    fingerprint: u64,
}

impl InputCountIdentity {
    fn from_fingerprint(
        tokenizer: &Arc<dyn TextTokenizer>,
        apply_chat_template: bool,
        fingerprint: u64,
    ) -> Self {
        Self {
            tokenizer: Arc::as_ptr(tokenizer).cast::<()>() as usize,
            apply_chat_template,
            fingerprint,
        }
    }

    /// Build an identity by fingerprinting `key`'s bytes.
    ///
    /// Test-facing: production derives the fingerprint during serialization in
    /// [`InputCountKey::for_extracted`], over the same byte stream this hashes.
    /// The fingerprint is a lookup accelerator only -- [`InputCountCache::lookup`]
    /// still compares the complete key, so a collision can affect admission,
    /// never measurement.
    #[cfg(all(test, feature = "test-util"))]
    fn new(tokenizer: &Arc<dyn TextTokenizer>, apply_chat_template: bool, key: &[u8]) -> Self {
        let mut hash = DefaultHasher::new();
        hash.write(key);
        Self::from_fingerprint(tokenizer, apply_chat_template, hash.finish())
    }
}

struct InputCountEntry {
    /// Reserves the address against reuse without retaining the tokenizer value.
    /// It is intentionally held for identity lifetime, not upgraded on lookup.
    _tokenizer: Weak<dyn TextTokenizer>,
    key: Vec<u8>,
    count: Option<usize>,
    last_used: u64,
}

struct InputCountCache {
    entries: HashMap<InputCountIdentity, InputCountEntry>,
    recency: BTreeMap<(u64, InputCountIdentity), ()>,
    ghosts: HashMap<u64, u64>,
    ghost_order: VecDeque<(u64, u64)>,
    bytes: usize,
    epoch: u64,
    admissions_since_sweep: usize,
    // Tests inject a shared atomic when exercising process contention; ordinary
    // fixtures receive a fresh budget, independent of parallel test headroom.
    #[cfg(test)]
    budget: Arc<AtomicUsize>,
    #[cfg(test)]
    thread_estimate: Arc<AtomicUsize>,
}

impl Default for InputCountCache {
    fn default() -> Self {
        // Production defaults are empty, infallible std tables. Each returned
        // TLS cache unregisters in Drop; tests inject an isolated estimate.
        INPUT_CACHE_THREADS.fetch_add(1, Ordering::Relaxed);
        Self {
            entries: HashMap::new(),
            recency: BTreeMap::new(),
            ghosts: HashMap::new(),
            ghost_order: VecDeque::new(),
            bytes: 0,
            epoch: 0,
            admissions_since_sweep: 0,
            #[cfg(test)]
            budget: Arc::new(AtomicUsize::new(0)),
            #[cfg(test)]
            thread_estimate: Arc::new(AtomicUsize::new(1)),
        }
    }
}

impl InputCountCache {
    fn thread_byte_limit(&self) -> usize {
        #[cfg(test)]
        let threads = self.thread_estimate.load(Ordering::Relaxed);
        #[cfg(not(test))]
        let threads = INPUT_CACHE_THREADS.load(Ordering::Relaxed);
        (INPUT_CACHE_PROCESS_BYTES / threads.max(1)).clamp(INPUT_CACHE_KEY_BYTES, INPUT_CACHE_BYTES)
    }

    fn trim_to_thread_share(&mut self) {
        let limit = self.thread_byte_limit();
        while self.bytes > limit {
            let Some(((_, oldest), ())) = self.recency.pop_first() else {
                break;
            };
            self.remove(oldest);
        }
    }

    fn budget(&self) -> &AtomicUsize {
        #[cfg(test)]
        {
            &self.budget
        }
        #[cfg(not(test))]
        {
            &INPUT_CACHE_LIVE_BYTES
        }
    }

    fn lookup(
        &mut self,
        identity: InputCountIdentity,
        key: &[u8],
    ) -> (Option<Option<usize>>, bool) {
        // Live threads can join after this cache fills. Reclaim our own excess
        // even on a hit, so continued accounting cannot monopolize old leases.
        self.trim_to_thread_share();
        self.epoch = self.epoch.saturating_add(1);
        if let Some(entry) = self.entries.get_mut(&identity)
            && entry.key == key
        {
            self.recency.remove(&(entry.last_used, identity));
            entry.last_used = self.epoch;
            self.recency.insert((entry.last_used, identity), ());
            return (Some(entry.count), false);
        }
        // Hash collisions may affect admission, never measurement: every count
        // hit above checks the complete key. One-shot captured-history inputs
        // retain only a bounded fingerprint, not a count or prompt copy.
        let mut ghost_hash = DefaultHasher::new();
        identity.hash(&mut ghost_hash);
        let ghost = ghost_hash.finish();
        if self.ghosts.remove(&ghost).is_some() {
            return (None, true);
        }
        while self.ghost_order.len() >= INPUT_GHOST_ENTRIES {
            if let Some((oldest, epoch)) = self.ghost_order.pop_front()
                && self.ghosts.get(&oldest) == Some(&epoch)
            {
                self.ghosts.remove(&oldest);
            }
        }
        self.ghosts.insert(ghost, self.epoch);
        self.ghost_order.push_back((ghost, self.epoch));
        (None, false)
    }

    fn remove(&mut self, identity: InputCountIdentity) {
        if let Some(old) = self.entries.remove(&identity) {
            self.recency.remove(&(old.last_used, identity));
            let bytes = old.key.capacity();
            self.bytes -= bytes;
            drop(old);
            self.budget().fetch_sub(bytes, Ordering::Relaxed);
        }
    }

    fn insert(&mut self, identity: InputCountIdentity, mut entry: InputCountEntry) {
        // Amortize the full Weak scan over admission trials, including failed
        // reservations. LRU pressure can reclaim these bytes between sweeps.
        if self.admissions_since_sweep == 0 && !self.entries.is_empty() {
            let dead = self
                .entries
                .iter()
                .filter_map(|(identity, entry)| {
                    (entry._tokenizer.strong_count() == 0).then_some(*identity)
                })
                .collect::<Vec<_>>();
            for identity in dead {
                self.remove(identity);
            }
        }
        self.admissions_since_sweep =
            (self.admissions_since_sweep + 1) % INPUT_DEAD_SWEEP_ADMISSIONS;
        entry.last_used = self.epoch;
        let bytes = entry.key.capacity();
        let limit = self.thread_byte_limit();
        if bytes > limit {
            return;
        }
        // Plan LRU victims before changing the cache. Their reservations can
        // transfer to the new entry; reserve only net growth, atomically, before
        // evicting anything. A rejected admission preserves every live entry.
        let mut victims = Vec::new();
        let mut reclaimed = 0;
        if let Some(old) = self.entries.get(&identity) {
            victims.push(identity);
            reclaimed += old.key.capacity();
        }
        let mut oldest_entries = self.recency.iter();
        while self.entries.len() - victims.len() >= INPUT_CACHE_ENTRIES
            || self.bytes - reclaimed + bytes > limit
        {
            let Some(((_, oldest), ())) = oldest_entries.next() else {
                return;
            };
            if *oldest != identity {
                victims.push(*oldest);
                reclaimed += self.entries[oldest].key.capacity();
            }
        }
        if !reserve_input_bytes(self.budget(), bytes.saturating_sub(reclaimed)) {
            // Under process contention, recycle our own oldest reservations
            // before giving up. Still do not evict until the retry succeeds.
            for ((_, oldest), ()) in oldest_entries {
                if reclaimed >= bytes {
                    break;
                }
                // Earlier victims precede this cursor; only the identity
                // replacement may still appear later in the recency index.
                if *oldest != identity {
                    victims.push(*oldest);
                    reclaimed += self.entries[oldest].key.capacity();
                }
            }
            if !reserve_input_bytes(self.budget(), bytes.saturating_sub(reclaimed)) {
                return;
            }
        }
        for victim in victims {
            if let Some(old) = self.entries.remove(&victim) {
                self.recency.remove(&(old.last_used, victim));
                self.bytes -= old.key.capacity();
                // Do not refund: the reservation is transferred, so no other
                // thread can steal it between eviction and insertion.
            }
        }
        self.budget()
            .fetch_sub(reclaimed.saturating_sub(bytes), Ordering::Relaxed);
        self.bytes += bytes;
        self.recency.insert((entry.last_used, identity), ());
        self.entries.insert(identity, entry);
    }
}

impl Drop for InputCountCache {
    fn drop(&mut self) {
        self.entries.clear();
        self.budget().fetch_sub(self.bytes, Ordering::Relaxed);
        INPUT_CACHE_THREADS.fetch_sub(1, Ordering::Relaxed);
    }
}

thread_local! {
    static INPUT_COUNTS: RefCell<InputCountCache> = RefCell::new(InputCountCache::default());
}

// Bound serialization while writing, before retaining or cloning arbitrary
// message/tool JSON. Oversized inputs simply use uncached exact accounting.
// The buffer hashes its own bytes as they are written, so the identity
// fingerprint costs no second pass over the finished key.
struct InputCountKey {
    bytes: Vec<u8>,
    fingerprint: DefaultHasher,
}

impl Write for InputCountKey {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if bytes.len() > INPUT_CACHE_KEY_BYTES - self.bytes.len() {
            return Err(std::io::Error::other("input count cache key limit"));
        }
        let required = self.bytes.len() + bytes.len();
        if required > self.bytes.capacity() {
            let capacity = self
                .bytes
                .capacity()
                .saturating_mul(2)
                .max(required)
                .min(INPUT_CACHE_KEY_BYTES);
            self.bytes.reserve_exact(capacity - self.bytes.len());
        }
        self.bytes.extend_from_slice(bytes);
        self.fingerprint.write(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl InputCountKey {
    fn lower_bound(extracted: &ExtractedPayload, apply_chat_template: bool) -> Option<usize> {
        // Raw string lengths and JSON node counts are cheap lower bounds.
        // Reject clearly oversized inputs without copying/escaping their text;
        // the bounded writer still catches escape expansion and punctuation.
        fn take(remaining: &mut usize, bytes: usize) -> bool {
            if bytes > *remaining {
                return false;
            }
            *remaining -= bytes;
            true
        }
        fn value_fits(value: &serde_json::Value, remaining: &mut usize) -> bool {
            match value {
                serde_json::Value::String(text) => take(remaining, text.len().saturating_add(2)),
                serde_json::Value::Array(values) => {
                    take(remaining, 2) && values.iter().all(|value| value_fits(value, remaining))
                }
                serde_json::Value::Object(values) => {
                    take(remaining, 2)
                        && values.iter().all(|(key, value)| {
                            take(remaining, key.len().saturating_add(3))
                                && value_fits(value, remaining)
                        })
                }
                _ => take(remaining, 1),
            }
        }
        let mut remaining = INPUT_CACHE_KEY_BYTES;
        let fits = extracted
            .texts
            .iter()
            .chain(&extracted.tool_texts)
            .all(|text| take(&mut remaining, text.len().saturating_add(2)))
            && (!apply_chat_template
                || extracted.messages.as_ref().is_none_or(|messages| {
                    messages
                        .iter()
                        .all(|value| value_fits(value, &mut remaining))
                }));
        fits.then_some(INPUT_CACHE_KEY_BYTES - remaining)
    }

    #[cfg(all(test, feature = "test-util"))]
    fn fits_budget(extracted: &ExtractedPayload, apply_chat_template: bool) -> bool {
        Self::lower_bound(extracted, apply_chat_template).is_some()
    }

    fn for_extracted(
        extracted: &ExtractedPayload,
        apply_chat_template: bool,
    ) -> Option<(Vec<u8>, u64)> {
        let lower_bound = Self::lower_bound(extracted, apply_chat_template)?;
        let messages = extracted
            .messages
            .as_deref()
            .filter(|items| !items.is_empty());
        // Small headroom covers ordinary JSON punctuation without a later
        // shrink/reallocation on every admitted key in a churning workload.
        let mut key = Self {
            bytes: Vec::with_capacity((lower_bound + 256).min(INPUT_CACHE_KEY_BYTES)),
            fingerprint: DefaultHasher::new(),
        };
        serde_json::to_writer(
            &mut key,
            &(
                &extracted.texts,
                &extracted.tool_texts,
                extracted.pretokenised_token_count,
                apply_chat_template.then_some(messages).flatten(),
            ),
        )
        .ok()?;
        Some((key.bytes, key.fingerprint.finish()))
    }
}

/// Exact sent-body token accounting with optional Hugging Face chat templates.
///
/// Matches Python `compute_input_token_count`: with `apply_chat_template` and
/// a chat-shaped body the templated count (generation prompt included) plus
/// tool text is returned; otherwise extracted texts are joined with one space
/// and encoded. Pre-tokenized token-id input is added on top. A body with
/// nothing tokenizable yields `None`.
pub struct EndpointInputTokenCounter {
    tokenizer: Arc<dyn TextTokenizer>,
    apply_chat_template: bool,
    dynamic_chat_template: bool,
}

/// One recorded reply a token-only host splices into rendered input.
///
/// The body is formatted with `probe` and `control`, then once per omitted
/// reply with that reply's ordinary-text `witness` while every other reply
/// stays a probe.
/// The first two are distinct private-use strings of different lengths that the
/// caller has checked are absent from every authored input, so an occurrence of
/// `probe` in the rendering can only be the reply, carried verbatim; any other
/// use of the reply text (its length, a case change, a slice) makes the renderings
/// differ by more than the substitution and is refused. Each reply's own witness
/// distinguishes intentional omission from a transform that collapses both
/// private-use strings to the same rendering.
pub struct ReplySplice<'a> {
    pub probe: String,
    pub control: String,
    pub witness: String,
    pub ids: &'a [u32],
}

impl<'a> ReplySplice<'a> {
    /// The `index`th reply of a body under `salt`, with its engine `ids`.
    pub fn new(salt: u64, index: usize, ids: &'a [u32]) -> Self {
        Self {
            probe: format!("\u{E000}PrObE-{salt:x}-{index}\u{E001}"),
            control: format!("\u{E003}CoNtRoL-{salt:x}-{index}\u{E004}"),
            witness: format!("Ordinary-Reply-Witness-{salt:x}-{index}"),
            ids,
        }
    }

    /// Whether any rendering string occurs in `authored` text.
    pub fn occurs_in(&self, authored: &str) -> bool {
        authored.contains(&self.probe)
            || authored.contains(&self.control)
            || authored.contains(&self.witness)
    }
}

/// The text live accounting encodes for one extracted payload when splicing.
#[derive(Clone, PartialEq)]
enum SpliceText {
    /// The chat template's rendering, then the tool texts encoded after it.
    Template { text: String, tools: Vec<String> },
    /// The bare texts joined with one space.
    Bare(String),
    /// Nothing tokenizable.
    Empty,
}

impl SpliceText {
    fn carries(&self, text: &str) -> bool {
        match self {
            Self::Template { text: rendered, .. } | Self::Bare(rendered) => rendered.contains(text),
            Self::Empty => false,
        }
    }
}

impl EndpointInputTokenCounter {
    /// Construct exact endpoint-aware input accounting.
    pub fn new(tokenizer: Arc<dyn TextTokenizer>, apply_chat_template: bool) -> Self {
        let dynamic_chat_template = tokenizer.has_dynamic_chat_template();
        Self {
            tokenizer,
            apply_chat_template,
            dynamic_chat_template,
        }
    }

    /// Render extracted inputs as client accounting tokenizes them, as the
    /// token ids a token-only host submits. This is [`Self::count_extracted`]'s
    /// rendering through [`Self::render`], with the same template call, so
    /// `ids.len()` is that count for the same payload: the chat template
    /// (generation prompt included) then the tool text when the template
    /// renders, else every extracted text joined with one space. A dynamic
    /// template is refused, because its rendering depends on the clock; a
    /// static one renders identically whenever it runs. Pre-tokenized input
    /// has no ids in an extracted payload and is refused.
    pub fn encode_extracted(
        &self,
        extracted: &ExtractedPayload,
    ) -> Result<Option<Vec<u32>>, String> {
        let template = match extracted
            .messages
            .as_deref()
            .filter(|messages| self.apply_chat_template && !messages.is_empty())
        {
            Some(_) if self.dynamic_chat_template => {
                return Err("a dynamic chat template cannot render time-free input ids".into());
            }
            Some(messages) => Some(
                self.tokenizer
                    .apply_chat_template(messages, true)
                    .map_err(|_| ()),
            ),
            None => None,
        };
        self.render::<Vec<u32>>(extracted, &mut true, template)
    }

    /// Which reply probes survive in the probe rendering. Callers use this to
    /// avoid rendering an ordinary witness for replies already known carried.
    pub fn reply_probes_present(
        &self,
        probe: &ExtractedPayload,
        replies: &[ReplySplice<'_>],
    ) -> Result<Vec<bool>, String> {
        let probe_text = self.splice_text(probe)?;
        Ok(replies
            .iter()
            .map(|reply| probe_text.carries(&reply.probe))
            .collect())
    }

    /// [`Self::encode_extracted`] for a body whose reply messages were
    /// formatted with `probe`, `control`, and one ordinary witness per omitted
    /// reply (see [`ReplySplice`]). The same rendering live accounting uses (the
    /// chat template's text then the tool text, else the bare texts joined
    /// with one space) is computed for every variant. Substituting every
    /// `control` string for its `probe` in the probe rendering must reproduce
    /// the control rendering exactly, which proves the rendering carries each
    /// reply only verbatim. If a reply's probe is absent but its own ordinary
    /// witness changes that rendering, the endpoint transformed both
    /// private-use strings to one value rather than intentionally ignoring
    /// that reply, and the splice is refused. The probe rendering is then
    /// encoded segment by segment between occurrences of the probes, and each
    /// occurrence contributes its reply's engine ids. A reply whose probe and
    /// witness both leave the rendering unchanged contributes nothing.
    /// Whitespace at bare-text occurrences is retained exactly as the live join
    /// produced it. Static segments are encoded independently: cross-reply BPE
    /// merges against unknown server text are outside live-count parity.
    pub fn encode_extracted_spliced(
        &self,
        probe: &ExtractedPayload,
        control: &ExtractedPayload,
        witnesses: &[ExtractedPayload],
        replies: &[ReplySplice<'_>],
    ) -> Result<Option<Vec<u32>>, String> {
        self.encode_extracted_spliced_with_authored_prefix(probe, control, witnesses, replies)
            .map(|ids| ids.map(|(ids, _)| ids))
    }

    /// [`Self::encode_extracted_spliced`], also returning the number of ids
    /// before the first reply actually carried by the rendering. Later authored
    /// messages do not reopen that prefix; a rendering with no carried reply is
    /// entirely authored. This lets hosted KV identity retain its generated-
    /// reply boundary without a second rendering or tokenization pass.
    pub fn encode_extracted_spliced_with_authored_prefix(
        &self,
        probe: &ExtractedPayload,
        control: &ExtractedPayload,
        witnesses: &[ExtractedPayload],
        replies: &[ReplySplice<'_>],
    ) -> Result<Option<(Vec<u32>, usize)>, String> {
        if replies.is_empty() {
            return Ok(self.encode_extracted(probe)?.map(|ids| {
                let authored_prefix = ids.len();
                (ids, authored_prefix)
            }));
        }
        if witnesses.len() != replies.len() {
            return Err("reply splicing requires one ordinary witness per reply".into());
        }
        if probe.pretokenised_token_count > 0
            || control.pretokenised_token_count > 0
            || witnesses
                .iter()
                .any(|witness| witness.pretokenised_token_count > 0)
        {
            return Err("pre-tokenized input cannot splice reply ids".into());
        }
        let probe_text = self.splice_text(probe)?;
        let control_text = self.splice_text(control)?;
        let mut substituted = probe_text.clone();
        for reply in replies {
            substituted = match substituted {
                SpliceText::Template { text, tools } => SpliceText::Template {
                    text: text.replace(&reply.probe, &reply.control),
                    tools,
                },
                SpliceText::Bare(text) => {
                    SpliceText::Bare(text.replace(&reply.probe, &reply.control))
                }
                SpliceText::Empty => SpliceText::Empty,
            };
        }
        if substituted != control_text {
            return Err(
                "the request rendering uses a spliced reply's text other than verbatim, so its engine ids have no position in the input"
                    .into(),
            );
        }
        for (reply, witness) in replies.iter().zip(witnesses) {
            if !probe_text.carries(&reply.probe) && self.splice_text(witness)? != probe_text {
                return Err(
                    "the request rendering collapses or transforms a spliced reply instead of carrying it verbatim, so its engine ids have no position in the input"
                        .into(),
                );
            }
        }
        match probe_text {
            SpliceText::Template { text, tools } => {
                let (mut ids, authored_prefix) = self.encode_between(&text, replies)?;
                if let Some(tools) = self.render_texts::<Vec<u32>>(&tools)? {
                    ids.extend(tools);
                }
                let authored_prefix = authored_prefix.unwrap_or(ids.len());
                Ok(Some((ids, authored_prefix)))
            }
            SpliceText::Bare(text) => {
                let (ids, authored_prefix) = self.encode_between(&text, replies)?;
                let authored_prefix = authored_prefix.unwrap_or(ids.len());
                Ok(Some((ids, authored_prefix)))
            }
            SpliceText::Empty => Ok(None),
        }
    }

    /// The text [`Self::encode_extracted`] would encode for `extracted`.
    fn splice_text(&self, extracted: &ExtractedPayload) -> Result<SpliceText, String> {
        if let Some(messages) = extracted
            .messages
            .as_deref()
            .filter(|messages| self.apply_chat_template && !messages.is_empty())
        {
            if self.dynamic_chat_template {
                return Err("a dynamic chat template cannot render time-free input ids".into());
            }
            if let Some(text) = self
                .tokenizer
                .render_chat_template(messages, true)
                .map_err(|error| error.to_string())?
            {
                return Ok(SpliceText::Template {
                    text,
                    tools: extracted.tool_texts.clone(),
                });
            }
        }
        Ok(if extracted.texts.is_empty() {
            SpliceText::Empty
        } else {
            SpliceText::Bare(extracted.texts.join(" "))
        })
    }

    /// Encode `text` segment by segment between reply probes, splicing each
    /// reply's ids in place of its probe. Segment whitespace is preserved,
    /// including the spaces produced by a bare-text join around the reply.
    fn encode_between(
        &self,
        text: &str,
        replies: &[ReplySplice<'_>],
    ) -> Result<(Vec<u32>, Option<usize>), String> {
        let mut ids = Vec::new();
        let mut first_reply = None;
        let mut rest = text;
        loop {
            let next = replies
                .iter()
                .filter_map(|reply| rest.find(&reply.probe).map(|at| (at, reply)))
                .min_by_key(|(at, _)| *at);
            let segment = next.map_or(rest, |(at, _)| &rest[..at]);
            if !segment.is_empty() {
                ids.extend(
                    self.tokenizer
                        .encode(segment)
                        .map_err(|error| error.to_string())?,
                );
            }
            let Some((at, reply)) = next else {
                return Ok((ids, first_reply));
            };
            first_reply.get_or_insert(ids.len());
            ids.extend_from_slice(reply.ids);
            rest = &rest[at + reply.probe.len()..];
        }
    }

    /// The one rendering both [`Self::count_extracted`] and
    /// [`Self::encode_extracted`] read. `template` is the chat-template
    /// outcome when one was attempted: `Ok(None)` and `Err` fall back to bare
    /// text, and `Err` also makes the result uncacheable.
    fn render<R: RenderedInput>(
        &self,
        extracted: &ExtractedPayload,
        cacheable: &mut bool,
        template: Option<Result<Option<R>, ()>>,
    ) -> Result<Option<R>, String> {
        let pretokenised = usize::try_from(extracted.pretokenised_token_count)
            .map_err(|_| "pre-tokenized input count exceeds usize".to_string())?;
        match template {
            Some(Ok(Some(rendered))) => {
                let tools = self
                    .render_texts::<R>(&extracted.tool_texts)?
                    .unwrap_or_else(R::empty);
                return Ok(Some(
                    rendered
                        .append(tools)
                        .append(R::pretokenised(pretokenised)?),
                ));
            }
            Some(Ok(None)) | None => {}
            // Preserve best-effort bare-text fallback, but retry a failed
            // template on the next record rather than caching its failure.
            Some(Err(())) => *cacheable = false,
        }
        if let Some(rendered) = self.render_texts::<R>(&extracted.texts)? {
            return Ok(Some(rendered.append(R::pretokenised(pretokenised)?)));
        }
        if pretokenised > 0 {
            return R::pretokenised(pretokenised).map(Some);
        }
        Ok(None)
    }

    fn render_texts<R: RenderedInput>(&self, texts: &[String]) -> Result<Option<R>, String> {
        if texts.is_empty() {
            return Ok(None);
        }
        R::text(self.tokenizer.as_ref(), &texts.join(" ")).map(Some)
    }

    /// Count one extracted payload; tokenizer failures surface as `Err`.
    ///
    /// Repeated exact inputs reuse a bounded per-OS-thread count, including
    /// absence, after second-sighting admission. The tokenizer and template
    /// policy are part of the identity; request UUIDs, authored hints, and
    /// non-token envelope fields are not. Dynamic templates bypass reuse.
    pub fn count_extracted(&self, extracted: &ExtractedPayload) -> Result<Option<usize>, String> {
        let dynamic_template = self.apply_chat_template
            && extracted
                .messages
                .as_ref()
                .is_some_and(|messages| !messages.is_empty())
            && self.dynamic_chat_template;
        let key = if dynamic_template {
            None
        } else {
            InputCountKey::for_extracted(extracted, self.apply_chat_template)
        };
        let (identity, key) = match key {
            Some((bytes, fingerprint)) => (
                Some(InputCountIdentity::from_fingerprint(
                    &self.tokenizer,
                    self.apply_chat_template,
                    fingerprint,
                )),
                Some(bytes),
            ),
            None => (None, None),
        };
        let (cached, admit) = match (identity, key.as_ref()) {
            (Some(identity), Some(key)) => INPUT_COUNTS
                .try_with(|cache| cache.borrow_mut().lookup(identity, key))
                .unwrap_or((None, false)),
            _ => (None, false),
        };
        if let Some(count) = cached {
            return Ok(count);
        }
        // No TLS borrow crosses an extension tokenizer call. Unavailable TLS
        // (including thread teardown) simply selects uncached exact accounting.
        let mut cacheable = true;
        let count = self.count_uncached(extracted, &mut cacheable, None, None)?;
        if cacheable
            && admit
            && let (Some(identity), Some(key)) = (identity, key)
        {
            let _ = INPUT_COUNTS.try_with(|cache| {
                cache.borrow_mut().insert(
                    identity,
                    InputCountEntry {
                        _tokenizer: Arc::downgrade(&self.tokenizer),
                        key,
                        count,
                        last_used: 0,
                    },
                );
            });
        }
        Ok(count)
    }

    fn count_uncached(
        &self,
        extracted: &ExtractedPayload,
        cacheable: &mut bool,
        prepared: Option<&TokenizerResult<Option<PreparedChatTemplate>>>,
        captured_at: Option<SystemTime>,
    ) -> Result<Option<usize>, String> {
        // A frozen template stands in for the messages it was rendered from, so
        // only the unprepared arm reads the extracted messages at all.
        let template = if self.apply_chat_template {
            match prepared {
                Some(Ok(template)) => Some(Ok(template
                    .as_ref()
                    .and_then(|template| template.count(self.tokenizer.as_ref())))),
                Some(Err(_)) => Some(Err(())),
                None => extracted
                    .messages
                    .as_deref()
                    .filter(|items| !items.is_empty())
                    .map(|messages| {
                        match captured_at {
                            Some(captured_at) => self.tokenizer.apply_prepared_chat_template(
                                &crate::model::exchange::ChatTemplateRequest {
                                    messages: messages.to_vec(),
                                    add_generation_prompt: true,
                                    captured_at,
                                },
                            ),
                            None => self.tokenizer.apply_chat_template(messages, true),
                        }
                        .map(|tokens| tokens.map(|tokens| tokens.len()))
                        .map_err(|_| ())
                    }),
            }
        } else {
            None
        };
        self.render::<usize>(extracted, cacheable, template)
    }
}

/// What one input rendering produces: a token count for client accounting,
/// or the token ids themselves for a token-only host.
trait RenderedInput: Sized {
    fn empty() -> Self;
    fn text(tokenizer: &dyn TextTokenizer, text: &str) -> Result<Self, String>;
    fn pretokenised(count: usize) -> Result<Self, String>;
    fn append(self, other: Self) -> Self;
}

impl RenderedInput for usize {
    fn empty() -> Self {
        0
    }
    fn text(tokenizer: &dyn TextTokenizer, text: &str) -> Result<Self, String> {
        tokenizer.count(text).map_err(|error| error.to_string())
    }
    fn pretokenised(count: usize) -> Result<Self, String> {
        Ok(count)
    }
    fn append(self, other: Self) -> Self {
        self + other
    }
}

impl RenderedInput for Vec<u32> {
    fn empty() -> Self {
        Vec::new()
    }
    fn text(tokenizer: &dyn TextTokenizer, text: &str) -> Result<Self, String> {
        tokenizer.encode(text).map_err(|error| error.to_string())
    }
    fn pretokenised(count: usize) -> Result<Self, String> {
        if count == 0 {
            Ok(Vec::new())
        } else {
            Err("pre-tokenized input carries no ids in an extracted payload".into())
        }
    }
    fn append(mut self, other: Self) -> Self {
        self.extend(other);
        self
    }
}

impl std::fmt::Debug for EndpointInputTokenCounter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EndpointInputTokenCounter")
            .field("tokenizer", &self.tokenizer.name())
            .field("apply_chat_template", &self.apply_chat_template)
            .finish()
    }
}

impl InputTokenCounter for EndpointInputTokenCounter {
    fn count_sent_input_tokens(
        &self,
        uuid: Uuid,
        sent: &dyn SentRequestInputs,
        _authored_input_tokens: usize,
    ) -> Option<usize> {
        let extracted = sent.extracted()?;
        let count = match (sent.prepared_chat_template(), sent.template_instant()) {
            (Some(prepared), instant) => {
                self.count_uncached(&extracted, &mut false, Some(prepared), instant)
            }
            (None, Some(instant))
                if extracted
                    .messages
                    .as_ref()
                    .is_some_and(|messages| !messages.is_empty()) =>
            {
                self.count_uncached(&extracted, &mut false, None, Some(instant))
            }
            (None, _) => self.count_extracted(&extracted),
        };
        match count {
            Ok(count) => count,
            Err(error) => {
                // Python suppresses ISL tokenization failures and leaves the
                // record's input count absent.
                tracing::debug!(uuid = %uuid, error = %error, "input token tokenization failed");
                None
            }
        }
    }

    fn reads_template_instant(&self) -> bool {
        self.apply_chat_template && self.dynamic_chat_template
    }

    fn prepare_chat_template(
        &self,
        extracted: &ExtractedPayload,
        captured_at: Option<SystemTime>,
    ) -> Option<TokenizerResult<Option<PreparedChatTemplate>>> {
        let captured_at = captured_at?;
        let messages = extracted
            .messages
            .as_deref()
            .filter(|messages| !messages.is_empty())?;
        self.reads_template_instant().then(|| {
            Ok(Some(PreparedChatTemplate::Deferred(
                crate::model::exchange::ChatTemplateRequest {
                    messages: messages.to_vec(),
                    add_generation_prompt: true,
                    captured_at,
                },
            )))
        })
    }

    fn needs_chat_messages(&self) -> bool {
        self.apply_chat_template
    }

    fn has_blocking_io(&self) -> bool {
        self.tokenizer.has_blocking_io()
    }
}

/// Existing endpoint policy for sent JSON beyond serde's shallow depth limit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeepJson {
    /// Use the bounded large-stack extraction worker.
    Allow,
    /// Leave deep input uncounted, preserving the WebSocket projection policy.
    Reject,
}

/// Owned input retained without decoding or invoking a tokenizer at dispatch.
/// Its exact endpoint and immutable bytes survive a dropped transport future.
pub enum SentInput {
    /// Canonical HTTP body or WebSocket input projection, still byte-native.
    Json {
        /// Exact immutable wire views; cloning retains their owner, not a copy.
        body: WireBody,
        /// The actual prepared dialect, not a registry-selected approximation.
        endpoint: Arc<dyn crate::endpoints::PreparedEndpoint>,
        /// Existing deep-input behavior for this transport.
        deep: DeepJson,
    },
    /// Input facts already emitted by a non-JSON transport after dispatch;
    /// absence remains distinct from an extracted, empty payload.
    Extracted(Option<ExtractedPayload>),
}

/// One sink's post-response client token accounting: visible output and
/// reasoning from the reconstructed response text, input from the sent body.
///
/// A run may serve several wire models, and the oracle tokenizes each of them
/// with its own alias-resolved tokenizer
/// (`InferenceResultParser.configure` keys `self.tokenizers` by wire model name
/// and `parse_request_record` reads `get_tokenizer(request_record.model_name)`;
/// `TokenizerConfig.get_tokenizer_name_for_model` returns the explicit
/// `tokenizer.name` when one is authored, else the model's own name). The
/// value carried here is therefore the run's *default* accounting plus an
/// optional per-model override table, and every dispatch resolves its own
/// model through [`Self::for_model`].
#[derive(Clone)]
pub struct RecordTokenAccounting {
    tokenizer: Arc<dyn TextTokenizer>,
    input: Arc<dyn InputTokenCounter>,
    needs_sent_inputs: bool,
    reads_template_instant: bool,
    /// Per-wire-model overrides; each entry is a leaf (its own table is empty).
    by_model: Arc<BTreeMap<String, RecordTokenAccounting>>,
    // Model-visible `strftime_now` uses wall time, not the injected transport
    // clock. Only this scalar is sampled before deferred report processing.
    template_clock: Arc<dyn Fn() -> SystemTime + Send + Sync>,
}

impl RecordTokenAccounting {
    /// Pair the response tokenizer with an input-count policy.
    pub fn new(tokenizer: Arc<dyn TextTokenizer>, input: Arc<dyn InputTokenCounter>) -> Self {
        let needs_sent_inputs = input.needs_sent_inputs();
        let reads_template_instant = input.reads_template_instant();
        Self {
            tokenizer,
            input,
            needs_sent_inputs,
            reads_template_instant,
            by_model: Arc::new(BTreeMap::new()),
            template_clock: Arc::new(SystemTime::now),
        }
    }

    /// Exact sent-body input accounting through `tokenizer`, the default for
    /// live runs.
    pub fn endpoint(tokenizer: Arc<dyn TextTokenizer>, apply_chat_template: bool) -> Self {
        let input = Arc::new(EndpointInputTokenCounter::new(
            tokenizer.clone(),
            apply_chat_template,
        ));
        Self::new(tokenizer, input)
    }

    /// Attach per-wire-model accounting to a run's default accounting.
    ///
    /// `by_model` is keyed by the wire model name a dispatch carries. A model
    /// absent from the table keeps the default, so a single-model run and any
    /// unlisted model behave exactly as before.
    #[must_use]
    pub fn with_models(mut self, by_model: BTreeMap<String, RecordTokenAccounting>) -> Self {
        self.by_model = Arc::new(by_model);
        self
    }

    /// The accounting for one dispatch's wire model.
    ///
    /// Returns `self` when the run has no per-model override for `model`, so
    /// the single-tokenizer path allocates nothing per request.
    #[must_use]
    pub fn for_model(&self, model: &str) -> &RecordTokenAccounting {
        self.by_model.get(model).unwrap_or(self)
    }

    /// The response tokenizer.
    pub fn tokenizer(&self) -> &Arc<dyn TextTokenizer> {
        &self.tokenizer
    }

    /// Prepare a template for the bounded deep-worker path. Every enabled
    /// dynamic or static template is rendered here into a frozen count, so
    /// neither a deep message tree nor its deferred render crosses back to the
    /// reactor. Disabled template accounting returns `None` without rendering.
    pub fn prepare_deep_chat_template(
        &self,
        extracted: &ExtractedPayload,
        captured_at: Option<SystemTime>,
    ) -> Option<TokenizerResult<Option<PreparedChatTemplate>>> {
        match self.input.prepare_chat_template(extracted, captured_at) {
            Some(Ok(Some(PreparedChatTemplate::Deferred(request)))) => Some(
                self.tokenizer
                    .apply_prepared_chat_template(&request)
                    .map(|tokens| {
                        tokens.map(|tokens| PreparedChatTemplate::TokenCount(tokens.len()))
                    }),
            ),
            Some(result) => Some(result),
            None if !self.input.needs_chat_messages() => None,
            None => {
                let messages = extracted.messages.as_deref()?;
                if messages.is_empty() {
                    return None;
                }
                Some(
                    match captured_at {
                        Some(captured_at) => self.tokenizer.apply_prepared_chat_template(
                            &crate::model::exchange::ChatTemplateRequest {
                                messages: messages.to_vec(),
                                add_generation_prompt: true,
                                captured_at,
                            },
                        ),
                        None => self.tokenizer.apply_chat_template(messages, true),
                    }
                    .map(|tokens| {
                        tokens.map(|tokens| PreparedChatTemplate::TokenCount(tokens.len()))
                    }),
                )
            }
        }
    }

    /// Retain one report's inputs without decoding, tokenizing or submitting work.
    /// Only immutable owners and a scalar template instant cross dispatch. All
    /// extraction and tokenizer callbacks run when the report is resolved.
    pub fn prepare(
        &self,
        clock: &dyn Clock,
        uuid: Uuid,
        response: Option<&ModelResponseMetadata>,
        sent: Option<(SentInput, usize)>,
    ) -> PendingTokenCounts {
        let prepared = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let sent = sent.map(|(input, authored)| {
                let input = if self.needs_sent_inputs {
                    input
                } else {
                    // Authored policies need the scalar, not the canonical
                    // body or its dataset pin, even while reports are queued.
                    SentInput::Extracted(None)
                };
                (input, authored)
            });
            let template_instant =
                (sent.is_some() && self.reads_template_instant).then(|| (self.template_clock)());
            Box::new(PreparedRecordCounts {
                uuid,
                accounting: self.clone(),
                visible: response.map_or(VisibleWork::Absent, |response| VisibleWork::Text {
                    content: response.content.clone(),
                    reasoning: response.reasoning.clone(),
                }),
                input: sent,
                template_instant,
            })
        }));
        PendingTokenCounts {
            work: prepared,
            is_virtual: clock.is_virtual(),
        }
    }

    /// Inject the model-visible template clock without altering transport timing.
    #[cfg(feature = "test-util")]
    #[must_use]
    pub fn with_template_clock(
        mut self,
        clock: impl Fn() -> SystemTime + Send + Sync + 'static,
    ) -> Self {
        self.template_clock = Arc::new(clock);
        for accounting in Arc::make_mut(&mut self.by_model).values_mut() {
            accounting.template_clock = self.template_clock.clone();
        }
        self
    }
}

/// One record's client token counts, each present only when it was requested.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RecordTokenCounts {
    /// Visible output and reasoning counts.
    pub visible: Option<VisibleTokenCounts>,
    /// Client input count; the inner `None` means nothing was tokenizable.
    pub input: Option<Option<usize>>,
}

impl RecordTokenCounts {
    pub(crate) fn emit(self, observer: &(impl RequestObserver + ?Sized), uuid: Uuid) {
        if let Some(visible) = self.visible {
            observer.on_visible_output_tokens(uuid, visible.output, visible.reasoning);
        }
        if let Some(input) = self.input {
            observer.on_input_tokens(uuid, input);
        }
    }
}

enum VisibleWork {
    Absent,
    Text {
        content: Option<String>,
        reasoning: Option<String>,
    },
    Counted(VisibleTokenCounts),
}

struct PreparedRecordCounts {
    uuid: Uuid,
    accounting: RecordTokenAccounting,
    visible: VisibleWork,
    input: Option<(SentInput, usize)>,
    template_instant: Option<SystemTime>,
}

impl PreparedRecordCounts {
    fn run(self) -> RecordTokenCounts {
        RecordTokenCounts {
            visible: match self.visible {
                VisibleWork::Absent => None,
                VisibleWork::Counted(counts) => Some(counts),
                VisibleWork::Text { content, reasoning } => Some(visible_token_counts(
                    self.uuid,
                    self.accounting.tokenizer.as_ref(),
                    content.as_deref(),
                    reasoning.as_deref(),
                )),
            },
            input: self.input.map(|(input, authored)| {
                if !self.accounting.needs_sent_inputs {
                    let sent = OwnedSentRequest {
                        extracted: None,
                        template_instant: self.template_instant,
                    };
                    return self
                        .accounting
                        .input
                        .count_sent_input_tokens(self.uuid, &sent, authored);
                }
                match input {
                    SentInput::Extracted(extracted) => {
                        let sent = OwnedSentRequest {
                            extracted,
                            template_instant: self.template_instant,
                        };
                        self.accounting
                            .input
                            .count_sent_input_tokens(self.uuid, &sent, authored)
                    }
                    SentInput::Json {
                        body,
                        endpoint,
                        deep,
                    } => {
                        let accounting = self.accounting.clone();
                        let instant = self.template_instant;
                        let mut sent = JsonSentRequest::from_wire_shared(
                            &body,
                            Arc::new(move |payload| endpoint.extract_payload_inputs(payload)),
                            Arc::new(move |extracted| {
                                accounting
                                    .prepare_deep_chat_template(extracted, instant)
                                    .unwrap_or(Ok(None))
                            }),
                        );
                        sent.deep = deep;
                        sent.template_instant = instant;
                        self.accounting
                            .input
                            .count_sent_input_tokens(self.uuid, &sent, authored)
                    }
                }
            }),
        }
    }
}

/// A report-processing failure, not an inference/provider failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenCountProcessingError {
    /// The shared pool could not start; no report work was run inline.
    PoolUnavailable,
    /// Input preparation or owned token counting panicked.
    Panicked,
}

impl From<crate::tokenizers::tokenize_pool::OffloadError> for TokenCountProcessingError {
    fn from(error: crate::tokenizers::tokenize_pool::OffloadError) -> Self {
        use crate::tokenizers::tokenize_pool::OffloadError;
        match error {
            OffloadError::PoolUnavailable => Self::PoolUnavailable,
            OffloadError::Panicked => Self::Panicked,
        }
    }
}

impl std::fmt::Display for TokenCountProcessingError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::PoolUnavailable => "record token processing failed: tokenize pool is unavailable",
            Self::Panicked => "record token processing failed: preparation or counting panicked",
        })
    }
}

impl std::error::Error for TokenCountProcessingError {}

/// Owned, observer-free token accounting. Neither preparation nor Drop submits work.
pub struct PendingTokenCounts {
    work: std::thread::Result<Box<PreparedRecordCounts>>,
    is_virtual: bool,
}

impl std::fmt::Debug for PendingTokenCounts {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("PendingTokenCounts { .. }")
    }
}

impl PendingTokenCounts {
    /// Attach original response text to the same unsubmitted input-count job.
    /// Prepared input/template authority and execution mode are unchanged.
    pub fn set_response(
        &mut self,
        response: &ModelResponseMetadata,
    ) -> Result<(), TokenCountProcessingError> {
        let work = self
            .work
            .as_mut()
            .map_err(|_| TokenCountProcessingError::Panicked)?;
        if !matches!(work.visible, VisibleWork::Counted(_)) {
            work.visible = VisibleWork::Text {
                content: response.content.clone(),
                reasoning: response.reasoning.clone(),
            };
        }
        Ok(())
    }

    /// Resolve only the visible counts needed by a dependent turn. Input owners
    /// remain pending for report processing; input failures cannot fail this
    /// dependency. A dropped await preserves the original text for later work.
    pub async fn resolve_visible_required(
        &mut self,
    ) -> Result<Option<VisibleTokenCounts>, TokenCountProcessingError> {
        let work = self
            .work
            .as_ref()
            .map_err(|_| TokenCountProcessingError::Panicked)?;
        let (content, reasoning) = match &work.visible {
            VisibleWork::Absent => return Ok(None),
            VisibleWork::Counted(counts) => return Ok(Some(*counts)),
            VisibleWork::Text { content, reasoning } => (content.clone(), reasoning.clone()),
        };
        let uuid = work.uuid;
        let tokenizer = work.accounting.tokenizer.clone();
        let count = move || {
            visible_token_counts(
                uuid,
                tokenizer.as_ref(),
                content.as_deref(),
                reasoning.as_deref(),
            )
        };
        let visible = if self.is_virtual {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(count))
                .map_err(|_| TokenCountProcessingError::Panicked)?
        } else {
            Offloaded::spawn_required(count)
                .await
                .map_err(TokenCountProcessingError::from)?
                .resolve()
                .await
                .map_err(TokenCountProcessingError::from)?
        };
        let work = self
            .work
            .as_mut()
            .map_err(|_| TokenCountProcessingError::Panicked)?;
        work.visible = VisibleWork::Counted(visible);
        Ok(Some(visible))
    }

    /// Resolve ordinary report work under the existing pool's report-only budget.
    /// Virtual clocks run the same computation inline without a wake or timer;
    /// real pool startup failure rejects work without executing it inline.
    pub async fn resolve(self) -> Result<RecordTokenCounts, TokenCountProcessingError> {
        self.resolve_inner(false).await
    }

    /// Resolve a genuine continuation/evidence dependency with the same algorithm,
    /// under the required budget rather than report admission. Required work is a
    /// causal dependency, so it does not queue behind ordinary report admission,
    /// but it cannot flood the pool and does not preempt submitted work.
    pub async fn resolve_required(self) -> Result<RecordTokenCounts, TokenCountProcessingError> {
        self.resolve_inner(true).await
    }

    async fn resolve_inner(
        self,
        is_required: bool,
    ) -> Result<RecordTokenCounts, TokenCountProcessingError> {
        let work = self.work.map_err(|_| TokenCountProcessingError::Panicked)?;
        if self.is_virtual {
            return std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work.run()))
                .map_err(|_| TokenCountProcessingError::Panicked);
        }
        let counts = if is_required {
            Offloaded::spawn_required(move || work.run())
                .await
                .map_err(TokenCountProcessingError::from)?
        } else {
            Offloaded::spawn_report(move || work.run())
                .await
                .map_err(TokenCountProcessingError::from)?
        };
        counts
            .resolve()
            .await
            .map_err(TokenCountProcessingError::from)
    }

    /// Saturating logical owned inputs, excluding shared tokenizer/cache state,
    /// allocator slack and opaque panic payloads. This is telemetry, not a quota.
    pub fn retained_bytes(&self) -> usize {
        let Ok(work) = &self.work else {
            return std::mem::size_of::<Self>();
        };
        let mut bytes =
            std::mem::size_of::<Self>().saturating_add(std::mem::size_of::<PreparedRecordCounts>());
        if let VisibleWork::Text { content, reasoning } = &work.visible {
            for text in [content, reasoning].into_iter().flatten() {
                bytes = bytes.saturating_add(text.len());
            }
        }
        if let Some((input, _)) = &work.input {
            match input {
                SentInput::Json { body, .. } => {
                    bytes = bytes.saturating_add(body.len());
                }
                SentInput::Extracted(None) => {}
                SentInput::Extracted(Some(extracted)) => {
                    for text in extracted.texts.iter().chain(&extracted.tool_texts) {
                        bytes = bytes.saturating_add(text.len());
                    }
                    if let Some(messages) = &extracted.messages {
                        for message in messages {
                            bytes = bytes.saturating_add(
                                crate::request_execution::measure::json_payload_bytes(message),
                            );
                        }
                    }
                }
            }
        }
        bytes
    }
}

impl std::fmt::Debug for RecordTokenAccounting {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RecordTokenAccounting")
            .field("tokenizer", &self.tokenizer.name())
            .finish_non_exhaustive()
    }
}

// Both suites drive `clock::test_util::frozen_clock`, which is behind
// core's `test-util` feature.
#[cfg(all(test, feature = "test-util"))]
#[path = "token_accounting/prepared_counts_tests.rs"]
#[expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "panic-lint ratchet: test module under cfg(all(test, ...)), which clippy does not treat as test code"
)]
mod prepared_counts_tests;

#[cfg(all(test, feature = "test-util"))]
#[expect(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::unreachable,
    reason = "panic-lint ratchet: test module under cfg(all(test, ...)), which clippy does not treat as test code"
)]
mod tests;
