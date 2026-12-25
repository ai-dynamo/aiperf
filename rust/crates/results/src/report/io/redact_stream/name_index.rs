// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Private disk Patricia index for original names, assigned names and suffixes.
//! Hashes select bounded-depth branches, never prove decoded name equality.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};

use sha2::{Digest, Sha256};

use super::{Arena, Span, invalid};

const EMPTY: u64 = u64::MAX;
const LEAF: u64 = 256;
const WIDTH: u64 = 96;

#[derive(Clone, Copy)]
pub(super) enum Namespace {
    Original,
    Assigned,
    Suffix,
}

#[derive(Clone, Copy)]
struct Node {
    digest: [u8; 32],
    // Branch: bit, left, right. Leaf: tag, object, start, length, value,
    // next exact-name collision entry, namespace. Unused words stay zero.
    words: [u64; 8],
}

fn bit(digest: &[u8; 32], at: u64) -> bool {
    digest[(at / 8) as usize] & (0x80 >> (at % 8)) != 0
}

impl Node {
    fn child(self, digest: &[u8; 32]) -> u64 {
        self.words[if bit(digest, self.words[0]) { 2 } else { 1 }]
    }

    fn leaf(digest: [u8; 32], namespace: Namespace, object: u64, name: Span, value: u64) -> Self {
        Self {
            digest,
            words: [
                LEAF,
                object,
                name.start,
                name.length,
                value,
                EMPTY,
                namespace as u64,
                0,
            ],
        }
    }

    fn matches(
        self,
        arena: &Arena,
        namespace: Namespace,
        object: u64,
        name: Span,
    ) -> io::Result<bool> {
        Ok(self.words[1] == object
            && self.words[6] == namespace as u64
            && arena.equal(
                Span {
                    start: self.words[2],
                    length: self.words[3],
                },
                name,
            )?)
    }
}

pub(super) struct NameIndex {
    file: File,
    root: u64,
    nodes: u64,
}

impl NameIndex {
    pub(super) fn new(file: File) -> io::Result<Self> {
        if file.metadata()?.len() != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "index spill must be empty",
            ));
        }
        Ok(Self {
            file,
            root: EMPTY,
            nodes: 0,
        })
    }

    fn fingerprint(
        arena: &Arena,
        namespace: Namespace,
        object: u64,
        name: Span,
    ) -> io::Result<[u8; 32]> {
        let mut hash = Sha256::new();
        hash.update((namespace as u64).to_le_bytes());
        hash.update(object.to_le_bytes());
        let mut reader = arena.reader(name)?;
        let mut bytes = [0; 8192];
        loop {
            let count = reader.read(&mut bytes)?;
            if count == 0 {
                return Ok(hash.finalize().into());
            }
            hash.update(&bytes[..count]);
        }
    }

    fn read(&mut self, at: u64) -> io::Result<Node> {
        if at >= self.nodes {
            return Err(invalid());
        }
        self.file
            .seek(SeekFrom::Start(at.checked_mul(WIDTH).ok_or_else(invalid)?))?;
        let mut bytes = [0; WIDTH as usize];
        self.file.read_exact(&mut bytes)?;
        let mut node = Node {
            digest: [0; 32],
            words: [0; 8],
        };
        node.digest.copy_from_slice(&bytes[..32]);
        for (index, word) in node.words.iter_mut().enumerate() {
            let mut value = [0; 8];
            value.copy_from_slice(&bytes[32 + index * 8..40 + index * 8]);
            *word = u64::from_le_bytes(value);
        }
        if node.words[0] > LEAF {
            return Err(invalid());
        }
        Ok(node)
    }

    fn write(&mut self, at: u64, node: Node) -> io::Result<()> {
        self.file
            .seek(SeekFrom::Start(at.checked_mul(WIDTH).ok_or_else(invalid)?))?;
        let mut bytes = [0; WIDTH as usize];
        bytes[..32].copy_from_slice(&node.digest);
        for (index, word) in node.words.iter().enumerate() {
            bytes[32 + index * 8..40 + index * 8].copy_from_slice(&word.to_le_bytes());
        }
        self.file.write_all(&bytes)
    }

    fn append(&mut self, node: Node) -> io::Result<u64> {
        let at = self.nodes;
        self.write(at, node)?;
        self.nodes = self.nodes.checked_add(1).ok_or_else(invalid)?;
        Ok(at)
    }

    fn leaf_for(&mut self, digest: &[u8; 32]) -> io::Result<Option<(u64, Node)>> {
        let mut at = self.root;
        if at == EMPTY {
            return Ok(None);
        }
        loop {
            let node = self.read(at)?;
            if node.words[0] == LEAF {
                return Ok(Some((at, node)));
            }
            at = node.child(digest);
        }
    }

    pub(super) fn get(
        &mut self,
        arena: &Arena,
        namespace: Namespace,
        object: u64,
        name: Span,
    ) -> io::Result<Option<u64>> {
        let digest = Self::fingerprint(arena, namespace, object, name)?;
        let Some((mut at, leaf)) = self.leaf_for(&digest)? else {
            return Ok(None);
        };
        if leaf.digest != digest {
            return Ok(None);
        }
        loop {
            let node = self.read(at)?;
            if node.matches(arena, namespace, object, name)? {
                return Ok(Some(node.words[4]));
            }
            at = node.words[5];
            if at == EMPTY {
                return Ok(None);
            }
        }
    }

    pub(super) fn set(
        &mut self,
        arena: &Arena,
        namespace: Namespace,
        object: u64,
        name: Span,
        value: u64,
    ) -> io::Result<()> {
        let digest = Self::fingerprint(arena, namespace, object, name)?;
        let new = Node::leaf(digest, namespace, object, name, value);
        let Some((leaf_at, leaf)) = self.leaf_for(&digest)? else {
            self.root = self.append(new)?;
            return Ok(());
        };
        if leaf.digest == digest {
            let mut at = leaf_at;
            loop {
                let mut node = self.read(at)?;
                if node.matches(arena, namespace, object, name)? {
                    node.words[4] = value;
                    return self.write(at, node);
                }
                if node.words[5] == EMPTY {
                    node.words[5] = self.append(new)?;
                    return self.write(at, node);
                }
                at = node.words[5];
            }
        }
        let split = digest
            .iter()
            .zip(leaf.digest)
            .enumerate()
            .find_map(|(index, (left, right))| {
                let different = *left ^ right;
                (different != 0).then(|| index as u64 * 8 + u64::from(different.leading_zeros()))
            })
            .ok_or_else(invalid)?;
        // Compressed branch bit positions strictly increase: a lookup visits
        // at most 256 branches, independent of object size or suffix ordinal.
        let mut at = self.root;
        let mut parent = None;
        loop {
            let node = self.read(at)?;
            if node.words[0] >= split {
                break;
            }
            parent = Some((at, node));
            at = node.child(&digest);
        }
        let added = self.append(new)?;
        let mut branch = Node {
            digest: [0; 32],
            words: [0; 8],
        };
        branch.words[0] = split;
        branch.words[1] = if bit(&digest, split) { at } else { added };
        branch.words[2] = if bit(&digest, split) { added } else { at };
        let branch_at = self.append(branch)?;
        if let Some((parent_at, mut node)) = parent {
            node.words[if bit(&digest, node.words[0]) { 2 } else { 1 }] = branch_at;
            self.write(parent_at, node)
        } else {
            self.root = branch_at;
            Ok(())
        }
    }
}
