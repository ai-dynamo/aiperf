// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exact executable-content identity for the selected runner distribution.
//!
//! The identity contract is the BLAKE3 digest of
//! `b"aiperf-runner-distribution-v1\0" || executable_bytes`. On Linux the
//! executing inode is opened through `/proc/self/exe`, so replacing the path
//! after process launch cannot make the capability process hash a different
//! image. Other platforms use their current-executable path because the Rust
//! standard library does not expose a portable executable handle.

use std::fs::File;
use std::io::{self, Read};

/// Versioned domain separating executable identities from every other digest.
pub const DISTRIBUTION_ID_DOMAIN: &[u8] = b"aiperf-runner-distribution-v1\0";

/// Source of the complete executable image used for identity computation.
///
/// The trait keeps image acquisition replaceable for platforms that can
/// provide a stronger process-image handle than a filesystem path.
pub trait ExecutableImageSource {
    /// Open the complete executable image associated with the current process.
    fn open_image(&self) -> io::Result<File>;
}

/// Platform-aware source for the image executing the current process.
#[derive(Clone, Copy, Debug, Default)]
pub struct CurrentExecutableImage;

impl ExecutableImageSource for CurrentExecutableImage {
    fn open_image(&self) -> io::Result<File> {
        #[cfg(target_os = "linux")]
        {
            File::open("/proc/self/exe")
        }

        #[cfg(not(target_os = "linux"))]
        {
            File::open(std::env::current_exe()?)
        }
    }
}

/// Compute the identity of the image executing the current process.
pub fn current_distribution_id() -> io::Result<String> {
    distribution_id_from_source(&CurrentExecutableImage)
}

/// Compute an executable identity through an injected image source.
pub fn distribution_id_from_source(source: &dyn ExecutableImageSource) -> io::Result<String> {
    let image = source.open_image()?;
    distribution_id_from_file(image)
}

/// Process-wide memo for [`current_distribution_id`].
///
/// A process that reads its identity more than once hashes its image once. The
/// memo only stores successes: an image that could not be read is retried
/// rather than cached as a permanent failure.
static CURRENT_DISTRIBUTION_ID: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// Compute the identity of the image executing this process at most once.
pub fn cached_current_distribution_id() -> io::Result<String> {
    if let Some(identity) = CURRENT_DISTRIBUTION_ID.get() {
        return Ok(identity.clone());
    }
    let identity = current_distribution_id()?;
    Ok(CURRENT_DISTRIBUTION_ID.get_or_init(|| identity).clone())
}

/// Placeholder yielded when a deferred identity cannot be resolved.
///
/// It is deliberately not a valid identity: every report-metadata validator
/// rejects it, so a process that cannot identify its image fails closed rather
/// than publishing a false provenance claim.
pub const UNRESOLVED_DISTRIBUTION_ID: &str = "blake3:unresolved";

/// A distribution identity that resolves at most once, and only when read.
///
/// Composition paths that never report provenance — static validation,
/// planning, `config validate`, `cache create` — must not pay the image hash.
/// Resolving on first access means such a process never hashes its image at
/// all, and a process that does read the identity hashes once.
///
/// The digest is exactly [`current_distribution_id`]'s, so a deferred identity
/// and an eagerly computed one are byte-identical.
#[derive(Clone)]
pub struct DistributionIdentity {
    state: std::sync::Arc<IdentityState>,
}

struct IdentityState {
    resolved: std::sync::OnceLock<String>,
    source: IdentitySource,
}

enum IdentitySource {
    /// An identity the caller already computed or injected.
    Known(String),
    /// The identity of the image executing this process.
    CurrentImage,
}

impl DistributionIdentity {
    /// Wrap an identity the caller already holds.
    pub fn known(identity: impl Into<String>) -> Self {
        Self {
            state: std::sync::Arc::new(IdentityState {
                resolved: std::sync::OnceLock::new(),
                source: IdentitySource::Known(identity.into()),
            }),
        }
    }

    /// Defer to the identity of the image executing this process.
    pub fn current_image() -> Self {
        Self {
            state: std::sync::Arc::new(IdentityState {
                resolved: std::sync::OnceLock::new(),
                source: IdentitySource::CurrentImage,
            }),
        }
    }

    /// The injected value, when this identity was constructed from one.
    ///
    /// Deferred identities report `None` even after resolution: callers use
    /// this to validate only values they did not produce themselves.
    pub fn known_value(&self) -> Option<&str> {
        match &self.state.source {
            IdentitySource::Known(identity) => Some(identity.as_str()),
            IdentitySource::CurrentImage => None,
        }
    }

    /// Resolve and cache this identity.
    pub fn resolve(&self) -> io::Result<&str> {
        if let Some(identity) = self.state.resolved.get() {
            return Ok(identity.as_str());
        }
        let identity = match &self.state.source {
            IdentitySource::Known(identity) => identity.clone(),
            IdentitySource::CurrentImage => cached_current_distribution_id()?,
        };
        Ok(self.state.resolved.get_or_init(|| identity).as_str())
    }

    /// Resolve, substituting [`UNRESOLVED_DISTRIBUTION_ID`] on failure.
    ///
    /// Callers that can surface the failure use [`Self::resolve`]; this exists
    /// for infallible diagnostic and envelope paths, where the sentinel is
    /// rejected by report validation rather than published as provenance.
    pub fn get(&self) -> &str {
        self.resolve().unwrap_or(UNRESOLVED_DISTRIBUTION_ID)
    }
}

impl From<String> for DistributionIdentity {
    fn from(identity: String) -> Self {
        Self::known(identity)
    }
}

impl From<&str> for DistributionIdentity {
    fn from(identity: &str) -> Self {
        Self::known(identity)
    }
}

/// Hash the image through a private read-only mapping of the handle the caller
/// opened.
///
/// The mapping is made from the *opened descriptor*, so the inode the process
/// is executing stays the thing hashed — the same guarantee the chunked reader
/// gives. Mapping instead of copying removes a full-image `read()` copy from
/// every process that composes an application: the shipped image is hundreds
/// of MiB and both the `profile` parent and its `--execute-v2` child pay it
/// before doing any work.
///
/// A mapping failure falls back to the chunked reader, so the digest is
/// identical either way.
#[cfg(target_os = "linux")]
fn distribution_id_from_file(mut image: File) -> io::Result<String> {
    use std::os::fd::AsRawFd;

    let length = image.metadata()?.len();
    let Ok(length) = usize::try_from(length) else {
        return distribution_id_from_reader(&mut image);
    };
    if length == 0 {
        return distribution_id_from_reader(&mut image);
    }
    // SAFETY: `image` is an open descriptor for the image being hashed and
    // `length` is its size. The mapping is read-only and private. The process
    // already executes from a mapping of this same inode, so a concurrent
    // truncation is already fatal to it and adds no new failure mode here.
    let mapped = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            length,
            libc::PROT_READ,
            libc::MAP_PRIVATE,
            image.as_raw_fd(),
            0,
        )
    };
    if mapped == libc::MAP_FAILED {
        return distribution_id_from_reader(&mut image);
    }
    // SAFETY: `mmap` returned a valid mapping of `length` readable bytes and
    // `mapped` is not `MAP_FAILED`.
    let bytes = unsafe { std::slice::from_raw_parts(mapped.cast::<u8>(), length) };
    let digest = digest_of(bytes);
    // SAFETY: `mapped`/`length` are exactly the mapping created above, and no
    // borrow of it outlives this call.
    unsafe {
        libc::munmap(mapped, length);
    }
    digest
}

/// Platforms without this crate's `mmap` path hash through the chunked reader.
#[cfg(not(target_os = "linux"))]
fn distribution_id_from_file(mut image: File) -> io::Result<String> {
    distribution_id_from_reader(&mut image)
}

/// The bounded rayon pool the digest runs on.
fn hash_pool() -> io::Result<rayon::ThreadPool> {
    let threads = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .min(HASH_MAX_THREADS);
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(io::Error::other)
}

/// Digest of the domain separator followed by `bytes`.
#[cfg(target_os = "linux")]
fn digest_of(bytes: &[u8]) -> io::Result<String> {
    let mut hasher = blake3::Hasher::new();
    hasher.update(DISTRIBUTION_ID_DOMAIN);
    hash_pool()?.install(|| {
        hasher.update_rayon(bytes);
    });
    Ok(format!("blake3:{}", hasher.finalize().to_hex()))
}

/// Read buffer for the streamed digest path.
///
/// BLAKE3's rayon path only pays off above ~128 KiB, and the shipped image is
/// hundreds of MiB, so a large chunk keeps every parallel unit busy while
/// bounding the one-shot allocation. This path is the fallback for a source
/// that cannot be mapped; the Linux image path maps the handle it opened
/// instead, which keeps the same inode the process is executing as the thing
/// hashed without copying it.
const HASH_CHUNK_BYTES: usize = 8 * 1024 * 1024;

/// Upper bound on the digest's worker threads.
///
/// BLAKE3's rayon path runs on the ambient pool. On a many-core host the
/// default pool (144 threads here) spends more CPU spinning on a short hash
/// than the hash itself costs, and that spin shows up as process CPU. A small
/// fixed fan-out keeps the wall-clock win without the CPU blow-up.
const HASH_MAX_THREADS: usize = 4;

fn distribution_id_from_reader(image: &mut dyn Read) -> io::Result<String> {
    let mut hasher = blake3::Hasher::new();
    hasher.update(DISTRIBUTION_ID_DOMAIN);
    let pool = hash_pool()?;

    let mut buffer = vec![0_u8; HASH_CHUNK_BYTES];
    loop {
        let count = image.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        // BLAKE3's tree hashing is independent of how the input is chunked, so
        // this is byte-identical to `hasher.update` over the same bytes.
        pool.install(|| {
            hasher.update_rayon(&buffer[..count]);
        });
    }

    Ok(format!("blake3:{}", hasher.finalize().to_hex()))
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    #[test]
    fn algorithm_is_domain_separated_and_byte_exact() {
        let mut image = Cursor::new(b"runner-image\0with-binary-bytes".as_slice());

        assert_eq!(
            distribution_id_from_reader(&mut image).unwrap(),
            "blake3:3cef527b3dd7185b4ab8590b425b730bd84d695f5c9e1a97302780b7056bf2e9"
        );
    }

    #[test]
    fn behavior_distinct_images_have_distinct_identities() {
        let mut first = Cursor::new(b"runner-image-a".as_slice());
        let mut second = Cursor::new(b"runner-image-b".as_slice());

        assert_ne!(
            distribution_id_from_reader(&mut first).unwrap(),
            distribution_id_from_reader(&mut second).unwrap()
        );
    }

    #[test]
    fn parallel_and_sequential_paths_agree_across_chunk_boundaries() {
        // A payload larger than the read chunk crosses several chunk boundaries
        // and exercises the rayon update path; the digest must equal the
        // sequential BLAKE3 digest over the same bytes.
        let payload: Vec<u8> = (0..(HASH_CHUNK_BYTES * 2 + 12_345))
            .map(|index| (index % 251) as u8)
            .collect();
        let mut sequential = blake3::Hasher::new();
        sequential.update(DISTRIBUTION_ID_DOMAIN);
        sequential.update(&payload);
        let expected = format!("blake3:{}", sequential.finalize().to_hex());

        let mut image = Cursor::new(payload);
        assert_eq!(distribution_id_from_reader(&mut image).unwrap(), expected);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn mapped_and_streamed_paths_agree_on_the_same_image() {
        // The mapping path must produce exactly the streamed path's digest for
        // the same bytes, including across the reader's chunk boundary.
        let payload: Vec<u8> = (0..(HASH_CHUNK_BYTES + 4096))
            .map(|index| (index % 251) as u8)
            .collect();
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("image");
        std::fs::write(&path, &payload).unwrap();

        let mapped = distribution_id_from_file(File::open(&path).unwrap()).unwrap();
        let streamed = distribution_id_from_reader(&mut Cursor::new(payload)).unwrap();

        assert_eq!(mapped, streamed);
    }

    #[test]
    fn deferred_identity_is_byte_identical_to_the_eager_digest() {
        // The deferred path must not change what the identity means.
        let deferred = DistributionIdentity::current_image();
        assert_eq!(
            deferred.resolve().unwrap(),
            current_distribution_id().unwrap().as_str()
        );
        // Resolution is cached: a second read is the same value.
        assert_eq!(deferred.get(), deferred.resolve().unwrap());
    }

    #[test]
    fn known_identity_never_consults_the_image() {
        let identity = DistributionIdentity::known("blake3:".to_owned() + &"a".repeat(64));

        assert_eq!(identity.known_value(), Some(identity.get()));
        assert_eq!(identity.get(), identity.resolve().unwrap());
        assert_eq!(
            identity.get(),
            format!("blake3:{}", "a".repeat(64)).as_str()
        );
    }

    #[test]
    fn unresolved_sentinel_is_not_a_valid_identity() {
        // A deferred identity that cannot resolve must yield a value every
        // report validator rejects, so it can never be published as provenance.
        assert!(UNRESOLVED_DISTRIBUTION_ID.strip_prefix("blake3:").is_some());
        assert_ne!(
            UNRESOLVED_DISTRIBUTION_ID
                .strip_prefix("blake3:")
                .unwrap_or_default()
                .len(),
            64
        );
    }

    #[test]
    fn current_image_is_readable() {
        let identity = current_distribution_id().unwrap();

        assert_eq!(identity.len(), "blake3:".len() + 64);
        assert!(
            identity["blake3:".len()..]
                .bytes()
                .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
        );
    }
}
