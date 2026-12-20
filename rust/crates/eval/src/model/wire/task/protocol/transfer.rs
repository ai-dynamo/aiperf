// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Standard-library-only inventory and pre-activation identity wire values.

use super::*;
use std::collections::BTreeSet;

/// Linux PATH_MAX includes the terminating NUL; link payloads do not.
pub const MAX_SYMLINK_BYTES: usize = 4095;

/// Export preserves links as target bytes, never as host filesystem operations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MemberKind {
    /// A regular file with exact length and SHA-256.
    File,
    /// A directory; length and digest must be zero.
    Dir,
    /// A symbolic link with exact raw target byte length and SHA-256.
    Symlink,
}

/// A relative member; links carry data, never authority to follow or install them.
#[derive(Clone, Eq, PartialEq)]
pub struct TransferMember {
    /// Canonical relative task path; `.` denotes the root directory itself.
    pub path: String,
    /// File, directory, or preserved symbolic link.
    pub kind: MemberKind,
    /// Unix permission and special bits, without file-type bits.
    pub mode: u32,
    /// Exact file or link-target byte length; zero for directories.
    pub length: u64,
    /// Exact file or link-target SHA-256; all zero for directories.
    pub sha256: [u8; 32],
}
impl fmt::Debug for TransferMember {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TransferMember")
            .field("kind", &self.kind)
            .field("length", &self.length)
            .finish_non_exhaustive()
    }
}

/// Private session/log archive metadata. This is descriptive data, not root authority.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PrivateArchiveMember {
    /// Exact original member and byte digest.
    pub member: TransferMember,
    /// Native Unix modification seconds, including pre-epoch values.
    pub modified_seconds: i64,
    /// Native subsecond timestamp; never substituted with collection time.
    pub modified_nanoseconds: u32,
    /// Original native owner, retained as descriptive archive metadata.
    pub uid: u32,
    /// Original native group, retained as descriptive archive metadata.
    pub gid: u32,
}

/// Encode native special-node omissions without inventing ordinary file members.
pub fn encode_private_archive_omissions(paths: &[String]) -> Result<Vec<u8>, ProtocolError> {
    if paths.len() > MAX_ITEMS {
        return Err(ProtocolError::Limit);
    }
    let mut output = VERSION.to_be_bytes().to_vec();
    put_u32(&mut output, paths.len() as u32);
    let mut seen = BTreeSet::new();
    for path in paths {
        relative(path)?;
        if !seen.insert(path) {
            return Err(ProtocolError::InvalidRequest);
        }
        put_string(&mut output, path)?;
    }
    bounded(output, MAX_FRAME_BYTES)
}

/// Decode exact canonical omission labels; they grant no payload or path authority.
pub fn decode_private_archive_omissions(bytes: &[u8]) -> Result<Vec<String>, ProtocolError> {
    let mut input = versioned(bytes)?;
    let mut paths = Vec::new();
    for _ in 0..input.count(MAX_ITEMS)? {
        paths.push(input.string()?);
    }
    end(&input)?;
    encode_private_archive_omissions(&paths)?;
    Ok(paths)
}

/// Encode one bounded private archive inventory without changing ordinary exports.
pub fn encode_private_archive_members(
    members: &[PrivateArchiveMember],
) -> Result<Vec<u8>, ProtocolError> {
    if members.len() > MAX_ITEMS {
        return Err(ProtocolError::Limit);
    }
    let mut out = VERSION.to_be_bytes().to_vec();
    put_u32(&mut out, members.len() as u32);
    let inventory: Vec<_> = members.iter().map(|item| item.member.clone()).collect();
    validate_members(&inventory)?;
    for item in members {
        if item.modified_nanoseconds >= 1_000_000_000 {
            return Err(ProtocolError::InvalidRequest);
        }
        put_members(&mut out, std::slice::from_ref(&item.member))?;
        out.extend_from_slice(&item.modified_seconds.to_be_bytes());
        put_u32(&mut out, item.modified_nanoseconds);
        put_u32(&mut out, item.uid);
        put_u32(&mut out, item.gid);
    }
    bounded(out, MAX_FRAME_BYTES)
}

/// Decode exact private metadata; reject duplicate paths, bad times and trailing bytes.
pub fn decode_private_archive_members(
    bytes: &[u8],
) -> Result<Vec<PrivateArchiveMember>, ProtocolError> {
    let mut input = versioned(bytes)?;
    let mut members = Vec::new();
    for _ in 0..input.count(MAX_ITEMS)? {
        let mut inventory = get_members(&mut input)?;
        if inventory.len() != 1 {
            return Err(ProtocolError::InvalidRequest);
        }
        members.push(PrivateArchiveMember {
            member: inventory.pop().ok_or(ProtocolError::InvalidRequest)?,
            modified_seconds: get_u64(&mut input)? as i64,
            modified_nanoseconds: input.u32()?,
            uid: input.u32()?,
            gid: input.u32()?,
        });
    }
    end(&input)?;
    encode_private_archive_members(&members)?;
    Ok(members)
}

/// Install inventory; data frames concatenate regular files in this order.
#[derive(Clone, Eq, PartialEq)]
pub struct InstallRequest {
    /// Absolute canonical destination root.
    pub root: String,
    /// Explicit owner of installed files and newly created directories.
    pub uid: u32,
    /// Explicit group of installed files and newly created directories.
    pub gid: u32,
    /// Unique relative members, including their declared digests.
    pub members: Vec<TransferMember>,
    /// Explicit directory members whose existing contents must be replaced.
    /// Paths are relative to `root`; an empty list preserves unrelated contents.
    pub replace_directories: Vec<String>,
}
impl fmt::Debug for InstallRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InstallRequest")
            .field("members", &self.members.len())
            .finish_non_exhaustive()
    }
}
impl InstallRequest {
    /// Validate the distinct create-new private-root operation. Ordinary Install
    /// retains its existing directory/replacement semantics and binary payload.
    pub fn validate_private_root(&self) -> Result<(), ProtocolError> {
        self.encode()?;
        if self.root == "/"
            || !self.replace_directories.is_empty()
            || self
                .members
                .iter()
                .any(|member| member.path == "." && member.mode != 0o700)
        {
            return Err(ProtocolError::InvalidRequest);
        }
        Ok(())
    }

    /// Encode strict versioned inventory and destination root.
    pub fn encode(&self) -> Result<Vec<u8>, ProtocolError> {
        absolute(&self.root)?;
        if self
            .members
            .iter()
            .any(|member| member.kind == MemberKind::Symlink)
        {
            return Err(ProtocolError::InvalidRequest);
        }
        let mut out = VERSION.to_be_bytes().to_vec();
        put_string(&mut out, &self.root)?;
        put_u32(&mut out, self.uid);
        put_u32(&mut out, self.gid);
        put_members(&mut out, &self.members)?;
        if self.replace_directories.len() > MAX_ITEMS {
            return Err(ProtocolError::Limit);
        }
        let mut seen = BTreeSet::new();
        put_u32(&mut out, self.replace_directories.len() as u32);
        for path in &self.replace_directories {
            if path != "." {
                relative(path)?;
            }
            if !seen.insert(path)
                || !self
                    .members
                    .iter()
                    .any(|member| member.path == *path && member.kind == MemberKind::Dir)
                || self.replace_directories.iter().any(|other| {
                    other != path
                        && (other == "."
                            || path == "."
                            || path
                                .strip_prefix(other)
                                .is_some_and(|suffix| suffix.starts_with('/')))
                })
            {
                return Err(ProtocolError::InvalidRequest);
            }
            put_string(&mut out, path)?;
        }
        bounded(out, MAX_REQUEST_BYTES)
    }
    /// Reject invalid paths, duplicates, unsupported kinds and trailing bytes.
    pub fn decode(bytes: &[u8]) -> Result<Self, ProtocolError> {
        let mut input = versioned(bytes)?;
        let request = Self {
            root: input.string()?,
            uid: input.u32()?,
            gid: input.u32()?,
            members: get_members(&mut input)?,
            replace_directories: {
                let mut paths = Vec::new();
                for _ in 0..input.count(MAX_ITEMS)? {
                    paths.push(input.string()?);
                }
                paths
            },
        };
        end(&input)?;
        request.encode()?;
        Ok(request)
    }
}

/// Export selections; absent selected files are omitted, but read failures fail.
#[derive(Clone, Eq, PartialEq)]
pub struct ExportRequest {
    /// Absolute canonical source root.
    pub root: String,
    /// Relative selected paths; empty selects the entire root.
    pub paths: Vec<String>,
    /// Maximum sum of regular-file bytes admitted to this transfer.
    pub max_bytes: u64,
    /// GNU tar exclusion patterns relative to each selected directory.
    /// The directory itself is retained; excluded descendants are never opened.
    pub exclude: Vec<String>,
}
impl fmt::Debug for ExportRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExportRequest")
            .field("paths", &self.paths.len())
            .field("max_bytes", &self.max_bytes)
            .finish_non_exhaustive()
    }
}
impl ExportRequest {
    /// Whether a member is excluded relative to its selected directory.
    /// Call before opening a descendant; exact selected roots remain inventoried.
    pub fn excludes_member(&self, path: &str) -> Result<bool, ProtocolError> {
        if self.exclude.is_empty() {
            return Ok(false);
        }
        if path == "." || self.paths.iter().any(|selected| selected == path) {
            return Ok(false);
        }
        if self.paths.is_empty() || self.paths.iter().any(|selected| selected == ".") {
            return matches_tar_exclusion(path, &self.exclude);
        }
        // Tar exclusions name archive members as stored; a full-path pattern
        // excludes regardless of the selected subtree it sits under.
        if matches_tar_exclusion(path, &self.exclude)? {
            return Ok(true);
        }
        for selected in &self.paths {
            if let Some(relative) = path
                .strip_prefix(selected)
                .and_then(|suffix| suffix.strip_prefix('/'))
                && matches_tar_exclusion(relative, &self.exclude)?
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Encode bounded canonical selections without task-side interpretation.
    pub fn encode(&self) -> Result<Vec<u8>, ProtocolError> {
        absolute(&self.root)?;
        if self.paths.len() > MAX_ITEMS {
            return Err(ProtocolError::Limit);
        }
        let mut seen = BTreeSet::new();
        let mut out = VERSION.to_be_bytes().to_vec();
        put_string(&mut out, &self.root)?;
        put_u32(&mut out, self.paths.len() as u32);
        for path in &self.paths {
            if path != "." {
                relative(path)?;
            }
            if !seen.insert(path) {
                return Err(ProtocolError::InvalidRequest);
            }
            put_string(&mut out, path)?;
        }
        out.extend_from_slice(&self.max_bytes.to_be_bytes());
        if self.exclude.len() > MAX_ITEMS {
            return Err(ProtocolError::Limit);
        }
        put_u32(&mut out, self.exclude.len() as u32);
        for pattern in &self.exclude {
            if pattern.contains('\0') {
                return Err(ProtocolError::InvalidRequest);
            }
            put_string(&mut out, pattern)?;
        }
        bounded(out, MAX_REQUEST_BYTES)
    }
    /// Decode exactly one versioned export request.
    pub fn decode(bytes: &[u8]) -> Result<Self, ProtocolError> {
        let mut input = versioned(bytes)?;
        let root = input.string()?;
        let mut paths = Vec::new();
        for _ in 0..input.count(MAX_ITEMS)? {
            paths.push(input.string()?);
        }
        let max_bytes = get_u64(&mut input)?;
        let mut exclude = Vec::new();
        for _ in 0..input.count(MAX_ITEMS)? {
            exclude.push(input.string()?);
        }
        end(&input)?;
        let request = Self {
            root,
            paths,
            max_bytes,
            exclude,
        };
        request.encode()?;
        Ok(request)
    }
}

/// GNU tar's default exclude matching: unanchored, wildcards match slashes,
/// and a match on any ancestor excludes its descendants. The archive oracle
/// uses `tar --exclude=PATTERN -C SOURCE .`, so candidates include `./`.
#[cfg(unix)]
fn matches_tar_exclusion(path: &str, patterns: &[String]) -> Result<bool, ProtocolError> {
    use std::ffi::{CString, c_char, c_int};
    unsafe extern "C" {
        fn fnmatch(pattern: *const c_char, string: *const c_char, flags: c_int) -> c_int;
    }
    let candidate = format!("./{path}");
    for pattern in patterns {
        let pattern = CString::new(pattern.as_str()).map_err(|_| ProtocolError::InvalidRequest)?;
        // A directory match prunes its entire subtree, including for patterns
        // such as '.' and 'build'. No FNM_PATHNAME/FNM_PERIOD restrictions.
        let mut ancestor = candidate.as_str();
        loop {
            let mut suffix = ancestor;
            loop {
                let value = CString::new(suffix).map_err(|_| ProtocolError::InvalidRequest)?;
                // SAFETY: both strings are live, NUL-terminated C strings.
                if unsafe { fnmatch(pattern.as_ptr(), value.as_ptr(), 0) } == 0 {
                    return Ok(true);
                }
                match suffix.split_once('/') {
                    Some((_, rest)) => suffix = rest,
                    None => break,
                }
            }
            match ancestor.rsplit_once('/') {
                Some((parent, _)) => ancestor = parent,
                None => break,
            }
        }
    }
    Ok(false)
}

#[cfg(not(unix))]
fn matches_tar_exclusion(_: &str, _: &[String]) -> Result<bool, ProtocolError> {
    Err(ProtocolError::InvalidRequest)
}

/// Identity lookup request, admitted only before Agent mutation by the runtime.
#[derive(Clone, Eq, PartialEq)]
pub struct ResolveRequest {
    /// Literal named or numeric user specification; never a shell expression.
    pub name: String,
}
impl fmt::Debug for ResolveRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ResolveRequest { name: [REDACTED] }")
    }
}
impl ResolveRequest {
    /// Encode a nonempty bounded user specification.
    pub fn encode(&self) -> Result<Vec<u8>, ProtocolError> {
        if self.name.is_empty() || self.name.len() > 256 || self.name.contains('\0') {
            return Err(ProtocolError::InvalidRequest);
        }
        let mut out = VERSION.to_be_bytes().to_vec();
        put_string(&mut out, &self.name)?;
        Ok(out)
    }
    /// Decode without performing a system lookup or assuming a fallback user.
    pub fn decode(bytes: &[u8]) -> Result<Self, ProtocolError> {
        let mut input = versioned(bytes)?;
        let request = Self {
            name: input.string()?,
        };
        end(&input)?;
        request.encode()?;
        Ok(request)
    }
}

/// Exact lookup result, captured before task-authored identity files can mutate.
#[derive(Clone, Eq, PartialEq)]
pub struct ResolvedUser {
    /// Effective numeric user.
    pub uid: u32,
    /// Effective numeric primary group.
    pub gid: u32,
    /// Exact supplementary groups, not an implicit initgroups operation.
    pub groups: Vec<u32>,
    /// Resolved absolute home path.
    pub home: String,
    /// Resolved absolute login shell path.
    pub shell: String,
}
impl fmt::Debug for ResolvedUser {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResolvedUser")
            .field("uid", &self.uid)
            .field("gid", &self.gid)
            .field("groups", &self.groups.len())
            .finish_non_exhaustive()
    }
}
impl ResolvedUser {
    /// Encode numeric IDs and bounded lookup metadata.
    pub fn encode(&self) -> Result<Vec<u8>, ProtocolError> {
        if self.groups.len() > 256
            || !self.home.starts_with('/')
            || !self.shell.starts_with('/')
            || self.home.contains('\0')
            || self.shell.contains('\0')
        {
            return Err(ProtocolError::InvalidRequest);
        }
        let mut out = VERSION.to_be_bytes().to_vec();
        put_u32(&mut out, self.uid);
        put_u32(&mut out, self.gid);
        put_u32(&mut out, self.groups.len() as u32);
        for group in &self.groups {
            put_u32(&mut out, *group);
        }
        put_string(&mut out, &self.home)?;
        put_string(&mut out, &self.shell)?;
        bounded(out, MAX_FRAME_BYTES)
    }
    /// Decode exact numeric identity; no local host resolution is performed.
    pub fn decode(bytes: &[u8]) -> Result<Self, ProtocolError> {
        let mut input = versioned(bytes)?;
        let uid = input.u32()?;
        let gid = input.u32()?;
        let mut groups = Vec::new();
        for _ in 0..input.count(256)? {
            groups.push(input.u32()?);
        }
        let result = Self {
            uid,
            gid,
            groups,
            home: input.string()?,
            shell: input.string()?,
        };
        end(&input)?;
        result.encode()?;
        Ok(result)
    }
}

/// Encode one bounded manifest frame. Split inventories only between members.
pub fn encode_members(members: &[TransferMember]) -> Result<Vec<u8>, ProtocolError> {
    let mut out = VERSION.to_be_bytes().to_vec();
    put_members(&mut out, members)?;
    bounded(out, MAX_FRAME_BYTES)
}
/// Decode one exact manifest; session validation also checks cross-frame conflicts.
pub fn decode_members(bytes: &[u8]) -> Result<Vec<TransferMember>, ProtocolError> {
    if bytes.len() > MAX_FRAME_BYTES {
        return Err(ProtocolError::Limit);
    }
    let mut input = versioned(bytes)?;
    let members = get_members(&mut input)?;
    end(&input)?;
    validate_members(&members)?;
    Ok(members)
}

/// Validate an aggregate inventory independently of install admission or frame size.
/// Large trees use multiple bounded manifest frames and install requests.
pub fn validate_members(members: &[TransferMember]) -> Result<(), ProtocolError> {
    let mut paths = Vec::new();
    paths
        .try_reserve_exact(members.len())
        .map_err(|_| ProtocolError::Limit)?;
    let mut total = 0u64;
    for member in members {
        if member.path != "." || member.kind != MemberKind::Dir {
            relative(&member.path)?;
        }
        if member.mode & !0o7777 != 0
            || (member.kind == MemberKind::Dir && (member.length != 0 || member.sha256 != [0; 32]))
            || (member.kind == MemberKind::Symlink
                && (member.length == 0 || member.length > MAX_SYMLINK_BYTES as u64))
        {
            return Err(ProtocolError::InvalidRequest);
        }
        paths.push((member.path.as_str(), member.kind));
        total = total
            .checked_add(member.length)
            .ok_or(ProtocolError::Limit)?;
    }
    paths.sort_unstable_by_key(|(path, _)| *path);
    if paths.windows(2).any(|pair| pair[0].0 == pair[1].0) {
        return Err(ProtocolError::InvalidRequest);
    }
    for (path, _) in &paths {
        for (index, _) in path.match_indices('/') {
            if let Ok(parent) = paths.binary_search_by_key(&&path[..index], |(path, _)| *path)
                && paths[parent].1 != MemberKind::Dir
            {
                return Err(ProtocolError::InvalidRequest);
            }
        }
    }
    Ok(())
}
fn put_members(out: &mut Vec<u8>, members: &[TransferMember]) -> Result<(), ProtocolError> {
    if members.len() > MAX_ITEMS {
        return Err(ProtocolError::Limit);
    }
    validate_members(members)?;
    put_u32(
        out,
        u32::try_from(members.len()).map_err(|_| ProtocolError::Limit)?,
    );
    for member in members {
        put_string(out, &member.path)?;
        out.push(match member.kind {
            MemberKind::File => 0,
            MemberKind::Dir => 1,
            MemberKind::Symlink => 2,
        });
        put_u32(out, member.mode);
        out.extend_from_slice(&member.length.to_be_bytes());
        out.extend_from_slice(&member.sha256);
        if out.len() > MAX_REQUEST_BYTES {
            return Err(ProtocolError::Limit);
        }
    }
    Ok(())
}
fn get_members(input: &mut Decoder<'_>) -> Result<Vec<TransferMember>, ProtocolError> {
    let mut members = Vec::new();
    for _ in 0..input.count(MAX_ITEMS)? {
        let path = input.string()?;
        let kind = match input.byte()? {
            0 => MemberKind::File,
            1 => MemberKind::Dir,
            2 => MemberKind::Symlink,
            _ => return Err(ProtocolError::InvalidRequest),
        };
        let mode = input.u32()?;
        let length = get_u64(input)?;
        let mut sha256 = [0; 32];
        sha256.copy_from_slice(input.bytes(32)?);
        members.push(TransferMember {
            path,
            kind,
            mode,
            length,
            sha256,
        });
    }
    Ok(members)
}
fn relative(path: &str) -> Result<(), ProtocolError> {
    if path.is_empty()
        || path.len() > 4096
        || path.starts_with('/')
        || path.contains('\0')
        || path
            .split('/')
            .any(|p| p.is_empty() || p == "." || p == "..")
    {
        return Err(ProtocolError::InvalidRequest);
    }
    Ok(())
}
fn absolute(path: &str) -> Result<(), ProtocolError> {
    if path == "/" {
        return Ok(());
    }
    relative(
        path.strip_prefix('/')
            .ok_or(ProtocolError::InvalidRequest)?,
    )
}
pub(super) fn versioned(bytes: &[u8]) -> Result<Decoder<'_>, ProtocolError> {
    if bytes.len() > MAX_REQUEST_BYTES {
        return Err(ProtocolError::Limit);
    }
    let mut input = Decoder(bytes);
    if input.u32()? != VERSION {
        return Err(ProtocolError::Version);
    }
    Ok(input)
}
pub(super) fn end(input: &Decoder<'_>) -> Result<(), ProtocolError> {
    if input.0.is_empty() {
        Ok(())
    } else {
        Err(ProtocolError::InvalidRequest)
    }
}
pub(super) fn bounded(out: Vec<u8>, limit: usize) -> Result<Vec<u8>, ProtocolError> {
    if out.len() <= limit {
        Ok(out)
    } else {
        Err(ProtocolError::Limit)
    }
}
pub(super) fn get_u64(input: &mut Decoder<'_>) -> Result<u64, ProtocolError> {
    let b = input.bytes(8)?;
    Ok(u64::from_be_bytes([
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symlink_kind_is_additive_export_data_but_never_install_authority() {
        let link = TransferMember {
            path: "link".into(),
            kind: MemberKind::Symlink,
            mode: 0o777,
            length: 3,
            sha256: [42; 32],
        };
        let encoded = encode_members(std::slice::from_ref(&link)).unwrap();
        // Version, count, path length, path, then the additive kind byte.
        assert_eq!(encoded[4 + 4 + 4 + link.path.len()], 2);
        assert_eq!(decode_members(&encoded).unwrap(), vec![link.clone()]);
        let mut unknown = encoded.clone();
        unknown[4 + 4 + 4 + link.path.len()] = 3;
        assert!(decode_members(&unknown).is_err());
        assert!(
            InstallRequest {
                root: "/work".into(),
                uid: 0,
                gid: 0,
                members: vec![link.clone()],
                replace_directories: Vec::new(),
            }
            .encode()
            .is_err()
        );
        let mut install = VERSION.to_be_bytes().to_vec();
        put_string(&mut install, "/work").unwrap();
        put_u32(&mut install, 0);
        put_u32(&mut install, 0);
        put_members(&mut install, std::slice::from_ref(&link)).unwrap();
        put_u32(&mut install, 0);
        assert!(InstallRequest::decode(&install).is_err());
        for length in [0, MAX_SYMLINK_BYTES as u64 + 1] {
            let mut invalid = link.clone();
            invalid.length = length;
            assert!(encode_members(&[invalid]).is_err());
        }
        let mut longest = link.clone();
        longest.length = MAX_SYMLINK_BYTES as u64;
        assert!(encode_members(&[longest]).is_ok());
        let child = TransferMember {
            path: "link/child".into(),
            kind: MemberKind::File,
            ..link.clone()
        };
        assert!(validate_members(&[link, child]).is_err());
    }

    #[test]
    fn root_directory_member_and_selection_roundtrip_without_dot_paths() {
        let root = TransferMember {
            path: ".".into(),
            kind: MemberKind::Dir,
            mode: 0o777,
            length: 0,
            sha256: [0; 32],
        };
        let install = InstallRequest {
            root: "/sandbox".into(),
            uid: 0,
            gid: 0,
            members: vec![root.clone()],
            replace_directories: vec![".".into()],
        };
        assert_eq!(
            InstallRequest::decode(&install.encode().unwrap()).unwrap(),
            install
        );
        let export = ExportRequest {
            root: "/".into(),
            paths: vec![".".into()],
            max_bytes: u64::MAX,
            exclude: vec!["*.tmp".into()],
        };
        assert_eq!(
            ExportRequest::decode(&export.encode().unwrap()).unwrap(),
            export
        );
        assert!(!export.excludes_member(".").unwrap());
        assert!(export.excludes_member("nested/output.tmp").unwrap());
        let mut invalid = root.clone();
        invalid.kind = MemberKind::File;
        assert!(validate_members(&[invalid]).is_err());
        for path in ["./child", "child/.", "child/../other"] {
            let mut invalid = root.clone();
            invalid.path = path.into();
            assert!(validate_members(&[invalid]).is_err());
        }
    }

    #[test]
    fn directory_exclusions_roundtrip_and_match_tar_relative_names() {
        let mut request = ExportRequest {
            root: "/work".into(),
            paths: vec!["result".into()],
            max_bytes: u64::MAX,
            exclude: vec![
                "*.tmp".into(),
                "cache".into(),
                "./private/*".into(),
                "[ab].secret".into(),
                r"literal\*".into(),
            ],
        };
        let bytes = request.encode().unwrap();
        assert_eq!(ExportRequest::decode(&bytes).unwrap(), request);
        for prefix in 0..bytes.len() {
            assert!(ExportRequest::decode(&bytes[..prefix]).is_err());
        }
        for path in [
            "result/a.tmp",
            "result/nested/a.tmp",
            "result/nested/cache/child",
            "result/private/x",
            "result/nested/a.secret",
            "result/literal*",
        ] {
            assert!(request.excludes_member(path).unwrap(), "{path}");
        }
        for path in [
            "result",
            "result/kept.txt",
            "result/cache.txt",
            "result/private-elsewhere/x",
            "result/c.secret",
        ] {
            assert!(!request.excludes_member(path).unwrap(), "{path}");
        }
        request.exclude = vec![".".into()];
        assert!(!request.excludes_member("result").unwrap());
        assert!(request.excludes_member("result/child").unwrap());
        for pattern in ["result", "./result", "*"] {
            request.exclude = vec![pattern.into()];
            assert!(!request.excludes_member("result").unwrap(), "{pattern}");
            assert!(
                request.excludes_member("result/child").unwrap(),
                "{pattern}"
            );
        }
        request.paths = vec!["result".into(), "result/nested".into()];
        request.exclude = vec!["result/nested".into()];
        assert!(!request.excludes_member("result/nested").unwrap());
        assert!(request.excludes_member("result/nested/child").unwrap());
        assert!(!request.excludes_member("result/kept.txt").unwrap());
        request.exclude = vec!["invalid\0pattern".into()];
        assert!(request.encode().is_err());
    }

    #[test]
    fn directory_replacement_requires_exact_nonoverlapping_directory_members() {
        let dir = |path: &str| TransferMember {
            path: path.into(),
            kind: MemberKind::Dir,
            mode: 0o750,
            length: 0,
            sha256: [0; 32],
        };
        let mut request = InstallRequest {
            root: "/work".into(),
            uid: 0,
            gid: 0,
            members: vec![dir("result"), dir("result/nested")],
            replace_directories: vec!["result".into()],
        };
        assert_eq!(
            InstallRequest::decode(&request.encode().unwrap()).unwrap(),
            request
        );
        for paths in [
            vec!["../escape".into()],
            vec!["/escape".into()],
            vec!["result".into(), "result".into()],
            vec!["result".into(), "result/nested".into()],
            vec!["absent".into()],
        ] {
            request.replace_directories = paths;
            assert!(request.encode().is_err());
        }
        request.replace_directories = vec!["result".into()];
        request.members[0].kind = MemberKind::File;
        assert!(request.encode().is_err());
    }

    #[test]
    fn private_root_operation_is_explicit_and_strict_without_changing_ordinary_install() {
        let mut request = InstallRequest {
            root: "/private/new".into(),
            uid: 1701,
            gid: 1702,
            members: vec![TransferMember {
                path: ".".into(),
                kind: MemberKind::Dir,
                mode: 0o700,
                length: 0,
                sha256: [0; 32],
            }],
            replace_directories: Vec::new(),
        };
        request.validate_private_root().unwrap();
        let bytes = request.encode().unwrap();
        for length in 0..bytes.len() {
            assert!(InstallRequest::decode(&bytes[..length]).is_err());
        }
        let decoded = InstallRequest::decode(&bytes).unwrap();
        assert_eq!(decoded, request);
        decoded.validate_private_root().unwrap();
        let mut framed = Vec::new();
        write_frame(&mut framed, FrameKind::InstallPrivateRoot, &bytes).unwrap();
        let frame = read_frame(&mut framed.as_slice()).unwrap();
        assert_eq!(frame.kind, FrameKind::InstallPrivateRoot);
        assert_eq!(FrameKind::decode(9).unwrap(), FrameKind::InstallPrivateRoot);
        assert_eq!(FrameKind::decode(10).unwrap(), FrameKind::RetirePrivateRoot);
        assert_eq!(
            FrameKind::decode(11).unwrap(),
            FrameKind::RestorePrivateRoot
        );
        assert!(FrameKind::decode(12).is_err());
        request.members[0].mode = 0o755;
        assert!(request.validate_private_root().is_err());
        assert!(
            request.encode().is_ok(),
            "ordinary root permissions remain supported"
        );
        request.members[0].mode = 0o700;
        request.replace_directories = vec![".".into()];
        assert!(request.validate_private_root().is_err());
        assert!(
            request.encode().is_ok(),
            "ordinary replacement remains supported"
        );
        request.replace_directories.clear();
        request.root = "/".into();
        assert!(request.validate_private_root().is_err());
        assert!(request.encode().is_ok());
    }

    #[test]
    fn private_archive_omissions_are_strict_and_not_fabricated_members() {
        let paths = vec!["sessions/memory/sentinel".to_owned()];
        let bytes = encode_private_archive_omissions(&paths).unwrap();
        assert_eq!(decode_private_archive_omissions(&bytes).unwrap(), paths);
        for end in 0..bytes.len() {
            assert!(decode_private_archive_omissions(&bytes[..end]).is_err());
        }
        let mut extra = bytes;
        extra.push(0);
        assert!(decode_private_archive_omissions(&extra).is_err());
        for paths in [
            vec![".".into()],
            vec!["../auth".into()],
            vec!["/auth".into()],
            vec!["session".into(), "session".into()],
        ] {
            assert!(encode_private_archive_omissions(&paths).is_err());
        }
    }

    #[test]
    fn private_archive_metadata_is_exact_strict_and_readiness_is_not_completion() {
        let item = PrivateArchiveMember {
            member: TransferMember {
                path: "sessions/native.jsonl".into(),
                kind: MemberKind::File,
                mode: 0o640,
                length: 3,
                sha256: [42; 32],
            },
            modified_seconds: -1,
            modified_nanoseconds: 500_000_001,
            uid: 1701,
            gid: 1702,
        };
        let bytes = encode_private_archive_members(std::slice::from_ref(&item)).unwrap();
        assert_eq!(
            decode_private_archive_members(&bytes).unwrap().as_slice(),
            std::slice::from_ref(&item)
        );
        for end in 0..bytes.len() {
            assert!(decode_private_archive_members(&bytes[..end]).is_err());
        }
        let mut extra = bytes.clone();
        extra.push(0);
        assert!(decode_private_archive_members(&extra).is_err());
        assert!(encode_private_archive_members(&[item.clone(), item.clone()]).is_err());
        let mut invalid = item;
        invalid.modified_nanoseconds = 1_000_000_000;
        assert!(encode_private_archive_members(&[invalid]).is_err());
        let frame = |kind| Frame {
            kind,
            payload: Vec::new(),
        };
        let mut original = SessionValidator::private_root();
        assert_eq!(
            original.accept(frame(FrameKind::PrivateRootReady)).unwrap(),
            SessionEvent::PrivateRootReady
        );
        assert!(!original.is_terminal());
        assert_eq!(
            original.accept(frame(FrameKind::TransferComplete)).unwrap(),
            SessionEvent::TransferComplete
        );
        assert!(original.is_terminal());
        for kind in [
            FrameKind::PrivateRootReady,
            FrameKind::TransferData,
            FrameKind::RetirePrivateRoot,
        ] {
            assert!(original.accept(frame(kind)).is_err());
        }
        let mut duplicate = SessionValidator::private_root();
        duplicate
            .accept(frame(FrameKind::PrivateRootReady))
            .unwrap();
        assert!(
            duplicate
                .accept(frame(FrameKind::PrivateRootReady))
                .is_err()
        );
        assert!(!duplicate.is_terminal());
        assert!(
            SessionValidator::private_root()
                .accept(frame(FrameKind::TransferComplete))
                .is_err()
        );
        assert!(
            SessionValidator::install()
                .accept(frame(FrameKind::PrivateRootReady))
                .is_err()
        );
        for kind in [
            FrameKind::PrivateRootReady,
            FrameKind::RetirePrivateRoot,
            FrameKind::RestorePrivateRoot,
        ] {
            assert!(write_frame(Vec::new(), kind, &[1]).is_err());
        }
    }

    #[test]
    fn install_owner_is_explicit_and_every_truncated_request_is_rejected() {
        let request = InstallRequest {
            replace_directories: Vec::new(),
            root: "/work".into(),
            uid: 1701,
            gid: 1702,
            members: vec![TransferMember {
                path: "input".into(),
                kind: MemberKind::File,
                mode: 0o640,
                length: 3,
                sha256: [42; 32],
            }],
        };
        let bytes = request.encode().unwrap();
        assert_eq!(InstallRequest::decode(&bytes).unwrap(), request);
        for length in 0..bytes.len() {
            assert!(
                InstallRequest::decode(&bytes[..length]).is_err(),
                "prefix {length}"
            );
        }
        let mut trailing = bytes;
        trailing.push(0);
        assert!(InstallRequest::decode(&trailing).is_err());
    }
}
