// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Synthetic image/video persistence with endpoint-ready URL results.

use std::fs::File;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use aiperf_core::segment_store::segment::MediaKind;
use bytes::Bytes;
use url::Url;

use crate::content_server::{ContentServerError, Result};
use aiperf_workloads::dataset::media::MediaPublishResult;
use aiperf_workloads::dataset::media::synthetic::{
    InlineSyntheticMediaPublisher, SyntheticMediaFormat, SyntheticMediaPublisher,
};

/// Validate an advertised HTTP(S) base URL shared by both publisher modes.
fn checked_base_url(base_url: impl Into<String>) -> Result<String> {
    let base_url = base_url.into().trim_end_matches('/').to_owned();
    let parsed = Url::parse(&base_url)
        .map_err(|source| ContentServerError::url(base_url.clone(), source))?;
    if !matches!(parsed.scheme(), "http" | "https")
        || parsed.host_str().is_none()
        || !parsed.username().is_empty()
        || parsed.password().is_some()
    {
        return Err(ContentServerError::invalid(
            "content-server base URL must use http:// or https:// and include a host",
        ));
    }
    if parsed.path() != "/" || parsed.query().is_some() || parsed.fragment().is_some() {
        return Err(ContentServerError::invalid(
            "content-server base URL must not contain a path, query, or fragment",
        ));
    }
    Ok(base_url)
}

/// Publisher that writes synthetic images/videos under a served directory.
///
/// Every write goes through retained directory handles: the serving root is
/// pinned no-follow at construction, and each publish reacquires its media
/// subdirectory beneath that handle before staging and renaming the file inside
/// it. No published byte is written by pathname, so replacing a directory with
/// a symlink after it was checked cannot redirect a write outside the root.
#[derive(Debug)]
pub struct ContentServerMediaPublisher {
    content_dir: PathBuf,
    /// No-follow handle on the canonical serving root, retained for the
    /// publisher's lifetime; every media directory is created and reacquired
    /// relative to it.
    content_root: File,
    /// Precomputed `{content_dir}/images` and `{content_dir}/video` paths, used
    /// only to authorize the media directory by canonicalization; the write
    /// itself never resolves them.
    images_dir: PathBuf,
    video_dir: PathBuf,
    base_url: String,
    image_counter: AtomicU64,
    video_counter: AtomicU64,
    inline: InlineSyntheticMediaPublisher,
}

/// Served subdirectory for one persisted media kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MediaSubdir {
    Images,
    Video,
}

impl MediaSubdir {
    const fn name(self) -> &'static str {
        match self {
            Self::Images => "images",
            Self::Video => "video",
        }
    }
}

/// Allocate the next `{prefix}_{index:06}.{ext}` name in composition order.
///
/// Audio never reaches the file namespace (it is always inline). The counter
/// increment is the entire publication-side effect for the reference-only
/// mode, so both modes mint identical URL sequences for identical composition
/// walks.
fn next_name(
    image_counter: &AtomicU64,
    video_counter: &AtomicU64,
    format: SyntheticMediaFormat,
) -> Result<(MediaSubdir, String)> {
    let (subdir, prefix, counter) = match format.kind() {
        MediaKind::Image => (MediaSubdir::Images, "img", image_counter),
        MediaKind::Video => (MediaSubdir::Video, "vid", video_counter),
        MediaKind::Audio => {
            return Err(ContentServerError::invalid(
                "audio is always published inline",
            ));
        }
        MediaKind::Text => {
            return Err(ContentServerError::invalid(
                "text is never published as synthetic media",
            ));
        }
    };
    let index = counter
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
            current.checked_add(1)
        })
        .map(|previous| previous + 1)
        .map_err(|_| ContentServerError::invalid("content-server media file counter exhausted"))?;
    Ok((
        subdir,
        format!("{prefix}_{index:06}.{}", format.extension()),
    ))
}

/// Non-writing publisher for nonprimary worker groups: mints the exact URLs
/// the primary persists, without touching any filesystem.
///
/// Constructed only from the run's group identity (never an authored knob):
/// every group composes the identical corpus in the same order, so the counter
/// walk produces the primary's filenames; the primary's server answers them.
#[derive(Debug)]
pub struct ReferenceOnlyMediaPublisher {
    base_url: String,
    image_counter: AtomicU64,
    video_counter: AtomicU64,
    inline: InlineSyntheticMediaPublisher,
}

impl ReferenceOnlyMediaPublisher {
    /// A publisher that references the primary group's server without a local
    /// content root. No directory is opened, created, or canonicalized.
    pub fn reference_only(base_url: impl Into<String>) -> Result<Self> {
        Ok(Self {
            base_url: checked_base_url(base_url)?,
            image_counter: AtomicU64::new(0),
            video_counter: AtomicU64::new(0),
            inline: InlineSyntheticMediaPublisher,
        })
    }
}

impl SyntheticMediaPublisher for ReferenceOnlyMediaPublisher {
    fn publish(&self, format: SyntheticMediaFormat, encoded: Bytes) -> MediaPublishResult<Bytes> {
        if format.kind() == MediaKind::Audio {
            return self.inline.publish(format, encoded);
        }
        let (subdir, filename) = next_name(&self.image_counter, &self.video_counter, format)?;
        Ok(Bytes::from(format!(
            "{}/content/{}/{filename}",
            self.base_url,
            subdir.name()
        )))
    }
}

impl ContentServerMediaPublisher {
    /// Validate an existing content root and advertised HTTP(S) base URL, and
    /// pin the root with a no-follow handle for every later write.
    pub fn new(content_dir: impl AsRef<Path>, base_url: impl Into<String>) -> Result<Self> {
        let content_dir = content_dir.as_ref().canonicalize().map_err(|source| {
            ContentServerError::io(
                format!(
                    "canonicalizing content-server directory {}",
                    content_dir.as_ref().display()
                ),
                source,
            )
        })?;
        if !content_dir.is_dir() {
            return Err(ContentServerError::invalid(format!(
                "content-server path {} is not a directory",
                content_dir.display()
            )));
        }
        let base_url = checked_base_url(base_url)?;
        let content_root =
            aiperf_core::fsio::artifact_file::open_directory_no_follow_for_writes(&content_dir)
                .map_err(|error| {
                    ContentServerError::io(
                        format!(
                            "opening content-server directory {} with retained no-follow custody",
                            content_dir.display()
                        ),
                        fsio_io_error(error),
                    )
                })?;
        let images_dir = content_dir.join(MediaSubdir::Images.name());
        let video_dir = content_dir.join(MediaSubdir::Video.name());
        Ok(Self {
            content_dir,
            content_root,
            images_dir,
            video_dir,
            base_url,
            image_counter: AtomicU64::new(0),
            video_counter: AtomicU64::new(0),
            inline: InlineSyntheticMediaPublisher,
        })
    }

    /// Canonical serving root shared with the HTTP server.
    pub fn content_dir(&self) -> &Path {
        &self.content_dir
    }

    /// A held handle on `{content_dir}/{subdir}`, created if missing and
    /// confined to the serving root.
    ///
    /// The directory is resolved on every publish and deliberately not cached:
    /// it lives on a shared filesystem, so a deleted directory must be
    /// recreated and one replaced by a symlink must be re-checked rather than
    /// trusted from an earlier publish. Resolution mirrors the server's read
    /// side: a missing directory is created relative to the held root,
    /// canonicalization authorizes the target (an in-root symlink is allowed,
    /// an escaping one is refused), and every canonical component is then
    /// reacquired through descriptor-relative no-follow opens from the held
    /// root. A component swapped for a symlink or non-directory after the
    /// check is therefore refused rather than followed.
    fn media_dir(&self, subdir: MediaSubdir) -> Result<File> {
        let directory = match subdir {
            MediaSubdir::Images => &self.images_dir,
            MediaSubdir::Video => &self.video_dir,
        };
        if let Err(error) =
            aiperf_core::fsio::artifact_file::create_directory_at(&self.content_root, subdir.name())
        {
            let error = fsio_io_error(error);
            if error.kind() != std::io::ErrorKind::AlreadyExists {
                return Err(ContentServerError::io(
                    format!(
                        "creating content-server media directory {}",
                        directory.display()
                    ),
                    error,
                ));
            }
        }
        let canonical_directory = directory.canonicalize().map_err(|source| {
            ContentServerError::io(
                format!(
                    "canonicalizing content-server media directory {}",
                    directory.display()
                ),
                source,
            )
        })?;
        let Ok(relative) = canonical_directory.strip_prefix(&self.content_dir) else {
            return Err(ContentServerError::invalid(format!(
                "content-server media directory {} escapes serving root {}",
                canonical_directory.display(),
                self.content_dir.display()
            )));
        };
        #[cfg(test)]
        at_publish_step(PublishStep::DirectoryAuthorized);
        let refusal = |source| {
            ContentServerError::io(
                format!(
                    "refusing to publish into content-server media directory {}: it could not \
                     be reacquired beneath serving root {} without following a symlink or \
                     non-directory",
                    directory.display(),
                    self.content_dir.display()
                ),
                source,
            )
        };
        let mut held: Option<File> = None;
        for component in relative.components() {
            let Component::Normal(name) = component else {
                return Err(refusal(std::io::Error::from(
                    std::io::ErrorKind::InvalidInput,
                )));
            };
            let parent = held.as_ref().unwrap_or(&self.content_root);
            let child =
                aiperf_core::fsio::artifact_file::open_directory_at_for_writes(parent, name)
                    .map_err(|error| refusal(fsio_io_error(error)))?;
            held = Some(child);
        }
        match held {
            Some(held) => Ok(held),
            // The media name canonicalizes to the root itself (an in-root
            // `.` link); publish into the held root, as the path writer did.
            None => self.content_root.try_clone().map_err(|source| {
                ContentServerError::io("duplicating the held content-server root", source)
            }),
        }
    }
}

impl SyntheticMediaPublisher for ContentServerMediaPublisher {
    fn publish(&self, format: SyntheticMediaFormat, encoded: Bytes) -> MediaPublishResult<Bytes> {
        if format.kind() == MediaKind::Audio {
            return self.inline.publish(format, encoded);
        }
        let (subdir, filename) = next_name(&self.image_counter, &self.video_counter, format)?;
        let directory = self.media_dir(subdir)?;
        #[cfg(test)]
        at_publish_step(PublishStep::BeforeStaging);
        persist_media(&directory, &filename, &encoded).map_err(|source| {
            ContentServerError::io(
                format!(
                    "failed to publish content-server media {}/{filename}",
                    subdir.name()
                ),
                source,
            )
        })?;
        Ok(Bytes::from(format!(
            "{}/content/{}/{filename}",
            self.base_url,
            subdir.name()
        )))
    }
}

/// Recover the I/O error (and its kind) behind an fsio helper failure.
///
/// The fsio helpers used here report the operating-system error directly, so
/// its code or kind is preserved (`AlreadyExists` drives directory creation).
/// A context-wrapped failure keeps its full message as an opaque I/O error.
fn fsio_io_error<E>(error: E) -> std::io::Error
where
    E: AsRef<dyn std::error::Error + Send + Sync> + std::fmt::Display,
{
    match error.as_ref().downcast_ref::<std::io::Error>() {
        Some(source) => match source.raw_os_error() {
            Some(code) => std::io::Error::from_raw_os_error(code),
            None => std::io::Error::new(source.kind(), source.to_string()),
        },
        None => std::io::Error::other(format!("{error:#}")),
    }
}

/// Stage `encoded` under a fresh exclusive name inside the held `directory`,
/// then rename it over `filename` in that same directory.
///
/// The staged file is created no-follow and exclusively, and the rename is
/// relative to the held handle on both sides, so it replaces an existing leaf
/// (including a symlink) as an entry without following it. A failed write or
/// rename removes the staged entry.
#[cfg(unix)]
fn persist_media(directory: &File, filename: &str, encoded: &[u8]) -> std::io::Result<()> {
    use std::io::Write as _;
    use std::os::fd::AsRawFd;

    let (staged_name, mut staged) =
        aiperf_core::fsio::staging_name::create_staged(filename, |name| {
            aiperf_core::fsio::artifact_file::create_new_file_at(directory, name)
                .map_err(fsio_io_error)
        })?;
    let outcome = staged.write_all(encoded).and_then(|()| {
        let source = std::ffi::CString::new(staged_name.as_str()).map_err(std::io::Error::other)?;
        let destination = std::ffi::CString::new(filename).map_err(std::io::Error::other)?;
        // SAFETY: the held directory descriptor is live and both names are
        // checked single NUL-terminated components; `renameat` reads only them.
        let renamed = unsafe {
            libc::renameat(
                directory.as_raw_fd(),
                source.as_ptr(),
                directory.as_raw_fd(),
                destination.as_ptr(),
            )
        };
        if renamed == 0 {
            Ok(())
        } else {
            Err(std::io::Error::last_os_error())
        }
    });
    if outcome.is_err() {
        // Best effort: the staged name is unique to this publish, and the
        // primary failure is the error worth reporting.
        let _ = aiperf_core::fsio::artifact_file::remove_file_at(directory, &staged_name);
    }
    outcome
}

/// Stage `encoded` under a fresh exclusive name inside the held `directory`,
/// then rename it over `filename` in that same directory.
///
/// The staged file is created relative to the held handle without traversing a
/// reparse point, and the replacing rename names the held directory as its
/// root, so neither step resolves a pathname. A failed write or rename deletes
/// exactly the staged object through its own handle.
#[cfg(windows)]
fn persist_media(directory: &File, filename: &str, encoded: &[u8]) -> std::io::Result<()> {
    use std::io::Write as _;

    use aiperf_core::fsio::windows_nt;

    let (_, (mut staged, _)) = aiperf_core::fsio::staging_name::create_staged(filename, |name| {
        windows_nt::open_relative(
            directory,
            std::ffi::OsStr::new(name),
            windows_nt::writable_file_access(),
            windows_nt::FILE_CREATE,
            windows_nt::FILE_NON_DIRECTORY_FILE,
            windows_nt::FILE_ATTRIBUTE_NORMAL,
        )
    })?;
    let outcome = windows_nt::ensure_kind(&staged, false)
        .and_then(|()| staged.write_all(encoded))
        .and_then(|()| {
            windows_nt::rename_replace(&staged, directory, std::ffi::OsStr::new(filename))
        });
    if outcome.is_err() {
        // Best effort: delete disposition removes only the staged object.
        let _ = windows_nt::delete(&staged);
    }
    outcome
}

/// Refuses publication without descriptor-relative custody.
#[cfg(not(any(unix, windows)))]
fn persist_media(_directory: &File, _filename: &str, _encoded: &[u8]) -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "descriptor-relative content-server publication is unavailable",
    ))
}

/// Publication steps a test can interleave a filesystem swap with.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PublishStep {
    /// The media directory has been authorized against the serving root.
    DirectoryAuthorized,
    /// The published file is about to be staged in the media directory.
    BeforeStaging,
}

/// A test's swap action, run when publication reaches a step.
#[cfg(test)]
type PublishStepHook = Box<dyn FnMut(PublishStep)>;

#[cfg(test)]
thread_local! {
    /// Per-thread swap hook; publication is synchronous, so the hook runs on
    /// the publishing test's own thread and parallel tests never observe it.
    static PUBLISH_STEP_HOOK: std::cell::RefCell<Option<PublishStepHook>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
fn at_publish_step(step: PublishStep) {
    PUBLISH_STEP_HOOK.with(|hook| {
        if let Some(hook) = hook.borrow_mut().as_mut() {
            hook(step);
        }
    });
}

#[cfg(test)]
mod tests {
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;

    use aiperf_workloads::dataset::media::MediaPublishError;

    use super::*;

    #[test]
    fn images_and_videos_are_numbered_per_modality_while_audio_stays_inline() {
        let directory = tempfile::tempdir().unwrap();
        let publisher =
            ContentServerMediaPublisher::new(directory.path(), "http://host:8090").unwrap();

        let first_image = publisher
            .publish(
                SyntheticMediaFormat::ImagePng,
                Bytes::from_static(b"png-one"),
            )
            .unwrap();
        let second_image = publisher
            .publish(
                SyntheticMediaFormat::ImageJpeg,
                Bytes::from_static(b"jpeg-two"),
            )
            .unwrap();
        let video = publisher
            .publish(
                SyntheticMediaFormat::VideoWebM,
                Bytes::from_static(b"video"),
            )
            .unwrap();
        let audio = publisher
            .publish(SyntheticMediaFormat::AudioWav, Bytes::from_static(b"wav"))
            .unwrap();

        assert_eq!(
            first_image,
            "http://host:8090/content/images/img_000001.png"
        );
        assert_eq!(
            second_image,
            "http://host:8090/content/images/img_000002.jpeg"
        );
        assert_eq!(video, "http://host:8090/content/video/vid_000001.webm");
        assert_eq!(audio, format!("wav,{}", STANDARD.encode(b"wav")));
        assert_eq!(
            std::fs::read(directory.path().join("images/img_000001.png")).unwrap(),
            b"png-one"
        );
        assert_eq!(
            std::fs::read(directory.path().join("video/vid_000001.webm")).unwrap(),
            b"video"
        );
    }

    #[test]
    fn malformed_base_url_errors_redact_credentials_before_retention() {
        let error = checked_base_url(
            "https://user:secret@example.test:99999/content?token=secret-query&view=public",
        )
        .unwrap_err();
        let ContentServerError::Url { input, .. } = &error else {
            panic!("malformed port must retain the typed URL error");
        };
        assert_eq!(
            input,
            "https://<redacted>@example.test:99999/content?token=<redacted>&view=public"
        );

        let display = error.to_string();
        let converted = MediaPublishError::from(error).to_string();
        for message in [display, converted] {
            assert!(message.contains("invalid content-server URL"), "{message}");
            assert!(!message.contains("user:secret"), "userinfo leaked");
            assert!(!message.contains("secret-query"), "query token leaked");
            assert!(
                message.contains("https://<redacted>@example.test:99999/content"),
                "redacted authority and public path must survive: {message}"
            );
            assert!(message.contains("token=<redacted>"), "{message}");
            assert!(message.contains("view=public"), "{message}");
        }
    }

    #[test]
    fn publisher_rejects_non_origin_base_urls() {
        let directory = tempfile::tempdir().unwrap();

        for base_url in [
            "file:///tmp/content",
            "http://user@host:8090",
            "http://host:8090/nested",
            "http://host:8090?query=1",
        ] {
            assert!(ContentServerMediaPublisher::new(directory.path(), base_url).is_err());
            assert!(ReferenceOnlyMediaPublisher::reference_only(base_url).is_err());
        }
    }

    #[test]
    fn reference_only_mints_identical_urls_without_touching_the_filesystem() {
        let directory = tempfile::tempdir().unwrap();
        let writing = ContentServerMediaPublisher::new(directory.path(), "http://host:8090")
            .expect("writing publisher");
        let reference =
            ReferenceOnlyMediaPublisher::reference_only("http://host:8090").expect("reference");

        for format in [
            SyntheticMediaFormat::ImagePng,
            SyntheticMediaFormat::ImageJpeg,
            SyntheticMediaFormat::VideoWebM,
            SyntheticMediaFormat::ImagePng,
        ] {
            let written = writing
                .publish(format, Bytes::from_static(b"bytes"))
                .unwrap();
            let referenced = reference
                .publish(format, Bytes::from_static(b"bytes"))
                .unwrap();
            assert_eq!(
                written, referenced,
                "identical URL for the same walk position"
            );
        }
        // Audio stays inline in both modes and never consumes a file counter.
        let audio = reference
            .publish(SyntheticMediaFormat::AudioWav, Bytes::from_static(b"wav"))
            .unwrap();
        assert_eq!(audio, format!("wav,{}", STANDARD.encode(b"wav")));

        // The reference mode performed no filesystem work: only the writing
        // publisher's files exist under the root — three images (the repeated
        // PNG proves the counter walk continues) and one video.
        let mut files = Vec::new();
        for entry in std::fs::read_dir(directory.path().join("images")).unwrap() {
            files.push(entry.unwrap().file_name());
        }
        files.sort();
        assert_eq!(
            files,
            ["img_000001.png", "img_000002.jpeg", "img_000003.png"]
        );
        // Explicit std Result: the crate's `Result<T>` alias fixes the error
        // to `ContentServerError`, but `read_dir` yields `std::io::Error`.
        let videos: Vec<_> = std::fs::read_dir(directory.path().join("video"))
            .unwrap()
            .collect::<std::result::Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(videos.len(), 1);
    }

    #[test]
    fn reference_only_needs_no_content_root() {
        let publisher = ReferenceOnlyMediaPublisher::reference_only("http://host:8090").unwrap();
        let url = publisher
            .publish(SyntheticMediaFormat::ImagePng, Bytes::from_static(b"bytes"))
            .unwrap();
        assert_eq!(url, "http://host:8090/content/images/img_000001.png");
    }

    #[test]
    fn exhausted_counter_fails_without_wrapping_or_overwriting() {
        let directory = tempfile::tempdir().unwrap();
        let publisher =
            ContentServerMediaPublisher::new(directory.path(), "http://host:8090").unwrap();
        publisher.image_counter.store(u64::MAX, Ordering::Relaxed);

        let error = publisher
            .publish(
                SyntheticMediaFormat::ImagePng,
                Bytes::from_static(b"never-written"),
            )
            .unwrap_err();

        assert!(error.to_string().contains("counter exhausted"));
        assert_eq!(publisher.image_counter.load(Ordering::Relaxed), u64::MAX);
        assert!(!directory.path().join("images").exists());
    }

    #[cfg(unix)]
    #[test]
    fn publisher_rejects_media_subdirectory_symlink_escapes() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        symlink(outside.path(), directory.path().join("images")).unwrap();
        let publisher =
            ContentServerMediaPublisher::new(directory.path(), "http://host:8090").unwrap();

        let error = publisher
            .publish(
                SyntheticMediaFormat::ImagePng,
                Bytes::from_static(b"must-not-escape"),
            )
            .unwrap_err();

        assert!(error.to_string().contains("escapes serving root"));
        assert!(!outside.path().join("img_000001.png").exists());
    }

    #[cfg(unix)]
    #[test]
    fn atomic_publication_replaces_a_final_symlink_without_following_it() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        std::fs::create_dir(directory.path().join("images")).unwrap();
        let outside_file = outside.path().join("outside.png");
        std::fs::write(&outside_file, b"outside-must-survive").unwrap();
        let published_path = directory.path().join("images/img_000001.png");
        symlink(&outside_file, &published_path).unwrap();
        let publisher =
            ContentServerMediaPublisher::new(directory.path(), "http://host:8090").unwrap();

        publisher
            .publish(
                SyntheticMediaFormat::ImagePng,
                Bytes::from_static(b"published-inside-root"),
            )
            .unwrap();

        assert_eq!(
            std::fs::read(&outside_file).unwrap(),
            b"outside-must-survive"
        );
        assert_eq!(
            std::fs::read(&published_path).unwrap(),
            b"published-inside-root"
        );
        assert!(
            !std::fs::symlink_metadata(published_path)
                .unwrap()
                .file_type()
                .is_symlink()
        );
    }

    /// Run `publish` with `swap` applied once when publication reaches `step`.
    #[cfg(unix)]
    fn publish_with_swap_at<T>(
        step: PublishStep,
        swap: impl FnOnce() + 'static,
        publish: impl FnOnce() -> T,
    ) -> T {
        let mut swap = Some(swap);
        PUBLISH_STEP_HOOK.with(|hook| {
            *hook.borrow_mut() = Some(Box::new(move |reached| {
                if reached == step
                    && let Some(swap) = swap.take()
                {
                    swap();
                }
            }));
        });
        let outcome = publish();
        PUBLISH_STEP_HOOK.with(|hook| hook.borrow_mut().take());
        outcome
    }

    /// Move the real `{root}/images` aside (still inside the root) and plant a
    /// symlink to `outside` at its name.
    #[cfg(unix)]
    fn swap_images_for_outside_symlink(root: PathBuf, outside: PathBuf) -> impl FnOnce() {
        move || {
            std::fs::rename(root.join("images"), root.join("images.moved")).unwrap();
            std::os::unix::fs::symlink(&outside, root.join("images")).unwrap();
        }
    }

    #[cfg(unix)]
    fn entries(directory: &Path) -> Vec<std::ffi::OsString> {
        let mut names = std::fs::read_dir(directory)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect::<Vec<_>>();
        names.sort();
        names
    }

    #[cfg(unix)]
    #[test]
    fn swapping_the_authorized_media_directory_for_an_escaping_symlink_is_refused() {
        let directory = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let publisher =
            ContentServerMediaPublisher::new(directory.path(), "http://host:8090").unwrap();

        let outcome = publish_with_swap_at(
            PublishStep::DirectoryAuthorized,
            swap_images_for_outside_symlink(
                publisher.content_dir().to_path_buf(),
                outside.path().to_path_buf(),
            ),
            || {
                publisher.publish(
                    SyntheticMediaFormat::ImagePng,
                    Bytes::from_static(b"must-not-escape-after-swap"),
                )
            },
        );

        let error = outcome.expect_err("a swapped media directory must be refused");
        assert!(
            error.to_string().contains("refusing to publish"),
            "unexpected error: {error}"
        );
        assert!(
            entries(outside.path()).is_empty(),
            "nothing may be written outside the serving root"
        );
        assert!(entries(&directory.path().join("images.moved")).is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn swapping_the_held_media_directory_cannot_redirect_the_write() {
        let directory = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let publisher =
            ContentServerMediaPublisher::new(directory.path(), "http://host:8090").unwrap();

        publish_with_swap_at(
            PublishStep::BeforeStaging,
            swap_images_for_outside_symlink(
                publisher.content_dir().to_path_buf(),
                outside.path().to_path_buf(),
            ),
            || {
                publisher.publish(
                    SyntheticMediaFormat::ImagePng,
                    Bytes::from_static(b"stays-in-held-directory"),
                )
            },
        )
        .expect("the write lands in the held directory");

        assert!(
            entries(outside.path()).is_empty(),
            "nothing may be written outside the serving root"
        );
        // The bytes land in the directory object that was held, which the swap
        // moved aside inside the root; no staging leftovers remain.
        assert_eq!(
            entries(&directory.path().join("images.moved")),
            ["img_000001.png"]
        );
        assert_eq!(
            std::fs::read(directory.path().join("images.moved/img_000001.png")).unwrap(),
            b"stays-in-held-directory"
        );
    }

    #[cfg(unix)]
    #[test]
    fn publisher_writes_through_an_in_root_media_directory_symlink() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::create_dir(directory.path().join("store")).unwrap();
        std::os::unix::fs::symlink("store", directory.path().join("images")).unwrap();
        let publisher =
            ContentServerMediaPublisher::new(directory.path(), "http://host:8090").unwrap();

        publisher
            .publish(
                SyntheticMediaFormat::ImagePng,
                Bytes::from_static(b"in-root-target"),
            )
            .unwrap();

        assert_eq!(
            std::fs::read(directory.path().join("store/img_000001.png")).unwrap(),
            b"in-root-target"
        );
    }

    #[test]
    fn publisher_refuses_a_media_entry_that_is_not_a_directory() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("images"), b"not-a-directory").unwrap();
        let publisher =
            ContentServerMediaPublisher::new(directory.path(), "http://host:8090").unwrap();

        assert!(
            publisher
                .publish(
                    SyntheticMediaFormat::ImagePng,
                    Bytes::from_static(b"never-written"),
                )
                .is_err()
        );
        assert_eq!(
            std::fs::read(directory.path().join("images")).unwrap(),
            b"not-a-directory"
        );
    }
}
