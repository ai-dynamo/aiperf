// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Default manifest names from Harbor's Git task download directory context.

use aiperf_core::cpython_compat::repr::python_repr_str;
use sha1::{Digest, Sha1};

use super::registry::HarborRegistryMember;

impl HarborRegistryMember {
    /// Returns the source identity's directory name when `[task].name` is absent.
    /// Registry display names and caller-local checkout paths do not participate.
    /// Root HTTP userinfo is represented by the producer's opaque naming context,
    /// never reconstructed from or persisted alongside secret URL bytes.
    pub fn default_task_name(&self) -> String {
        if self.path() != "." {
            return self
                .path()
                .rsplit('/')
                .next()
                .unwrap_or_default()
                .to_owned();
        }
        self.root_default_task_name.clone().unwrap_or_else(|| {
            git_task_cache_name(self.git_url(), Some(self.git_commit_id()), self.path())
        })
    }
}

/// Harbor's Git task download (c3cc0d2) cache name: `shortuuid.uuid(str(GitTaskId))`;
/// the resolved directory basename supplies the default task name at the
/// repository root.
pub fn git_task_cache_name(git_url: &str, commit: Option<&str>, task_path: &str) -> String {
    // At the repository root, Path('.').name is empty, so the cache UUID itself
    // supplies that name. Keep original commit case and Python repr quoting.
    let identity = format!(
        "git_url={} git_commit_id={} path=PosixPath({})",
        python_repr_str(git_url),
        commit.map_or_else(|| "None".to_owned(), python_repr_str),
        python_repr_str(task_path),
    );
    // shortuuid 1.0.13 chooses DNS (not URL) because this
    // Pydantic string begins with `git_url=`, then encodes UUIDv5 in base 57.
    let mut hash = Sha1::new();
    hash.update(uuid::Uuid::NAMESPACE_DNS.as_bytes());
    hash.update(identity.as_bytes());
    let digest = hash.finalize();
    let mut bytes = [0_u8; 16];
    bytes.copy_from_slice(&digest[..16]);
    bytes[6] = (bytes[6] & 0x0f) | 0x50;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    let mut value = u128::from_be_bytes(bytes);
    const ALPHABET: &[u8] = b"23456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
    let mut encoded = [ALPHABET[0]; 22];
    for digit in encoded.iter_mut().rev() {
        *digit = ALPHABET[(value % ALPHABET.len() as u128) as usize];
        value /= ALPHABET.len() as u128;
    }
    encoded.into_iter().map(char::from).collect()
}

#[cfg(test)]
mod tests {
    use super::git_task_cache_name;

    #[test]
    fn root_names_match_immutable_harbor_and_shortuuid_source_fixtures() {
        // Generated from c3cc0d2's actual GitTaskId class,
        // pinned Pydantic 2.13.5 / pydantic-core 2.46.5 and cached shortuuid
        // 1.0.13 (SHA-256
        // a656d135c1520a2d177bfb3bd24a600835b9200acb7c52f3abc50e4c286a80fa).
        for (url, revision, expected) in [
            (
                "https://example.org/harbor/tasks.git",
                "a".repeat(40),
                "hfyuPJBF4pwTYkW5dpi8hd",
            ),
            (
                "git@host:repo.git",
                "AB".repeat(32),
                "P2p7ayjSiHxeYsNFnoetz3",
            ),
            (
                "https://example.org/it's.git",
                "a".repeat(40),
                "XeV7QsXbtxiJw8B6xVgBvY",
            ),
            (
                "https://example.org/任务.git",
                "a".repeat(40),
                "j98mQLDByjDyUiSdf5Runi",
            ),
        ] {
            assert_eq!(git_task_cache_name(url, Some(&revision), "."), expected);
        }
    }
}
