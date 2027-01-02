// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Raw GNU/PAX fixtures inspect logical bytes and private raw-name spans.

use super::*;

fn append_header(file: &mut File, kind: tar::EntryType, name: &[u8], stored: u64) -> tar::Header {
    let mut header = tar::Header::new_gnu();
    assert!(name.len() <= 100);
    header.as_mut_bytes()[..name.len()].copy_from_slice(name);
    header.set_entry_type(kind);
    header.set_mode(0o751);
    header.set_size(stored);
    header.set_cksum();
    file.write_all(header.as_bytes()).unwrap();
    header
}
fn padding(file: &mut File, length: u64) {
    let zeros = [0; BLOCK as usize];
    file.write_all(&zeros[..(rounded(length).unwrap() - length) as usize])
        .unwrap();
}
fn entry(file: &mut File, kind: tar::EntryType, name: &[u8], body: &[u8]) {
    append_header(file, kind, name, body.len() as u64);
    file.write_all(body).unwrap();
    padding(file, body.len() as u64);
}
fn record(key: &[u8], value: &[u8]) -> Vec<u8> {
    let mut length = key.len() + value.len() + 4;
    loop {
        let actual = length.to_string().len() + 1 + key.len() + 1 + value.len() + 1;
        if actual == length {
            break;
        }
        length = actual;
    }
    let mut bytes = format!("{length} ").into_bytes();
    bytes.extend(key);
    bytes.push(b'=');
    bytes.extend(value);
    bytes.push(b'\n');
    bytes
}
fn pax(file: &mut File, fields: &[(&[u8], &[u8])], global: bool) {
    let mut bytes = Vec::new();
    for (key, value) in fields {
        bytes.extend(record(key, value));
    }
    entry(
        file,
        if global {
            tar::EntryType::new(b'g')
        } else {
            tar::EntryType::new(b'x')
        },
        b"PaxHeaders/entry",
        &bytes,
    );
}
fn finish(raw: &mut NamedTempFile) {
    raw.write_all(&[0; 1024]).unwrap();
}
fn identity(raw: &NamedTempFile) -> ([u8; 32], u64) {
    let mut source = raw.reopen().unwrap();
    let mut hash = Sha256::new();
    let mut length = 0;
    let mut buffer = [0; CHUNK];
    loop {
        let count = source.read(&mut buffer).unwrap();
        if count == 0 {
            break;
        }
        hash.update(&buffer[..count]);
        length += count as u64;
    }
    (hash.finalize().into(), length)
}
fn admitted(raw: &NamedTempFile) -> ArchiveInventory {
    let (hash, length) = identity(raw);
    normalize(raw.as_file(), hash, length, &mut || Ok(())).unwrap()
}
fn span(inventory: &ArchiveInventory, span: ByteSpan) -> Vec<u8> {
    let mut file = inventory.names.reader().unwrap();
    file.seek(SeekFrom::Start(span.offset)).unwrap();
    let mut bytes = vec![0; span.length as usize];
    file.read_exact(&mut bytes).unwrap();
    bytes
}
fn payload(inventory: &ArchiveInventory, member: &ArchiveMember) -> Vec<u8> {
    let mut file = inventory.payloads.reader().unwrap();
    file.seek(SeekFrom::Start(member.payload_offset)).unwrap();
    let mut bytes = vec![0; member.length as usize];
    file.read_exact(&mut bytes).unwrap();
    bytes
}

#[test]
fn tar_member_inventory_exceeds_command_protocol_item_limit() {
    // Raw artifact streams are not bounded TransferMember manifests. Keep the
    // high-cardinality guard here without materializing thousands of durable
    // files on every fresh verification and retained retry in shared_tests.
    let count = 4200;
    assert!(count > crate::model::wire::task::protocol::MAX_ITEMS);
    let mut raw = NamedTempFile::new().unwrap();
    for ordinal in 0..count {
        entry(
            raw.as_file_mut(),
            tar::EntryType::Regular,
            format!("member-{ordinal:04}").as_bytes(),
            ordinal.to_string().as_bytes(),
        );
    }
    finish(&mut raw);
    let inventory = admitted(&raw);
    assert_eq!(inventory.members.len(), count);
    for (ordinal, member) in inventory.members.iter().enumerate() {
        assert_eq!(member.kind, MemberKind::File);
        assert_eq!(
            span(&inventory, member.raw_path),
            format!("member-{ordinal:04}").as_bytes()
        );
        assert_eq!(payload(&inventory, member), ordinal.to_string().as_bytes());
    }
}

#[test]
fn timestamp_custody_retains_header_sign_and_effective_raw_pax_text() {
    use crate::runs::trial::artifact::payload::ArtifactMtime;
    let mut raw = NamedTempFile::new().unwrap();
    let mut header = tar::Header::new_gnu();
    header.set_entry_type(tar::EntryType::file());
    header.set_path("positive").unwrap();
    header.set_mode(0o644);
    header.set_size(0);
    header.set_mtime(1_700_000_001);
    header.set_cksum();
    let mut positive = [0; 12];
    positive.copy_from_slice(&header.as_bytes()[136..148]);
    raw.write_all(header.as_bytes()).unwrap();
    header.set_path("negative").unwrap();
    header.as_mut_bytes()[136..148].fill(0xff);
    header.set_cksum();
    raw.write_all(header.as_bytes()).unwrap();
    let mut time = vec![b'0'; CHUNK * 2 + 7];
    time.extend_from_slice(b"1700000000.123456789");
    pax(raw.as_file_mut(), &[(b"mtime", &time)], true);
    entry(raw.as_file_mut(), tar::EntryType::file(), b"global", b"A");
    pax(raw.as_file_mut(), &[(b"mtime", b"-0.000000001")], false);
    entry(raw.as_file_mut(), tar::EntryType::file(), b"local", b"B");
    entry(
        raw.as_file_mut(),
        tar::EntryType::file(),
        b"global-again",
        b"C",
    );
    finish(&mut raw);
    let inventory = admitted(&raw);
    assert_eq!(
        inventory.members[0].mtime,
        Some(ArtifactMtime::Header { bytes: positive })
    );
    assert_eq!(
        inventory.members[1].mtime,
        Some(ArtifactMtime::Header { bytes: [0xff; 12] })
    );
    for (ordinal, expected) in [
        (2, time.as_slice()),
        (3, b"-0.000000001".as_slice()),
        (4, time.as_slice()),
    ] {
        let mtime = inventory.members[ordinal].mtime.unwrap();
        assert_eq!(span(&inventory, mtime.span().unwrap()), expected);
    }
    assert_eq!(payload(&inventory, &inventory.members[3]), b"B");
}

#[test]
fn buffered_canonical_names_cross_chunks_and_preserve_raw_and_following_spans() {
    let mut raw = NamedTempFile::new().unwrap();
    let mut name = vec![b'x'; CHUNK * 3 + 17];
    name.extend_from_slice(b"/./leaf//");
    pax(raw.as_file_mut(), &[(b"path", &name)], false);
    entry(
        raw.as_file_mut(),
        tar::EntryType::file(),
        b"placeholder",
        b"first",
    );
    entry(
        raw.as_file_mut(),
        tar::EntryType::file(),
        b"./after",
        b"second",
    );
    finish(&mut raw);
    let (hash, length) = identity(&raw);
    let mut checkpoints = 0;
    let inventory = normalize(raw.as_file(), hash, length, &mut || {
        checkpoints += 1;
        Ok(())
    })
    .unwrap();
    let mut canonical = vec![b'x'; CHUNK * 3 + 17];
    canonical.extend_from_slice(b"/leaf");
    assert_eq!(span(&inventory, inventory.members[0].raw_path), name);
    assert_eq!(span(&inventory, inventory.members[0].path), canonical);
    assert_eq!(span(&inventory, inventory.members[1].path), b"after");
    assert_eq!(payload(&inventory, &inventory.members[0]), b"first");
    assert_eq!(payload(&inventory, &inventory.members[1]), b"second");
    assert!(checkpoints > 3);
}

#[test]
fn ordinary_headers_empty_dirs_raw_names_links_and_hardlinks_keep_content_and_identity() {
    let mut raw = NamedTempFile::new().unwrap();
    entry(raw.as_file_mut(), tar::EntryType::dir(), b"./", b"");
    entry(raw.as_file_mut(), tar::EntryType::dir(), b"./empty/", b"");
    entry(
        raw.as_file_mut(),
        tar::EntryType::file(),
        b"./raw-\xff",
        b"content",
    );
    let mut link = tar::Header::new_gnu();
    link.set_entry_type(tar::EntryType::symlink());
    link.set_mode(0o777);
    link.set_size(0);
    link.as_mut_bytes()[..6].copy_from_slice(b"./link");
    link.as_mut_bytes()[157..170].copy_from_slice(b"../../raw-\xff!!");
    link.set_cksum();
    raw.write_all(link.as_bytes()).unwrap();
    let mut hard = tar::Header::new_gnu();
    hard.set_entry_type(tar::EntryType::hard_link());
    hard.set_mode(0o751);
    hard.set_size(0);
    hard.as_mut_bytes()[..6].copy_from_slice(b"./hard");
    hard.as_mut_bytes()[157..164].copy_from_slice(b"./raw-\xff");
    hard.set_cksum();
    raw.write_all(hard.as_bytes()).unwrap();
    entry(
        raw.as_file_mut(),
        tar::EntryType::fifo(),
        b"../ignored-fifo",
        b"",
    );
    entry(
        raw.as_file_mut(),
        tar::EntryType::character_special(),
        b"ignored-device",
        b"",
    );
    finish(&mut raw);
    let result = admitted(&raw);
    assert_eq!(result.members.len(), 5);
    assert_eq!(result.raw_sha256, identity(&raw).0);
    assert_eq!(result.raw_length, identity(&raw).1);
    assert_eq!(span(&result, result.members[0].path), b"");
    assert_eq!(span(&result, result.members[1].path), b"empty");
    assert_eq!(result.members[1].kind, MemberKind::Dir);
    assert_eq!(span(&result, result.members[2].raw_path), b"./raw-\xff");
    assert_eq!(span(&result, result.members[2].path), b"raw-\xff");
    assert_eq!(payload(&result, &result.members[2]), b"content");
    assert_eq!(result.members[2].mode, 0o751);
    assert_eq!(result.members[3].kind, MemberKind::Symlink);
    assert_eq!(payload(&result, &result.members[3]), b"../../raw-\xff!!");
    assert_eq!(
        span(&result, result.members[3].link_target.unwrap()),
        b"../../raw-\xff!!"
    );
    assert_eq!(payload(&result, &result.members[4]), b"content");
    assert!(result.members[4].hardlink_target.is_some());
    assert_eq!(result.members[4].sha256, result.members[2].sha256);
}

#[test]
fn pax_sizes_are_authoritative_duplicates_last_win_and_global_scope_persists() {
    let mut raw = NamedTempFile::new().unwrap();
    pax(raw.as_file_mut(), &[(b"path", b"global")], true);
    pax(
        raw.as_file_mut(),
        &[
            (b"path", b"wrong"),
            (b"path", b"./actual"),
            (b"size", b"513"),
        ],
        false,
    );
    append_header(raw.as_file_mut(), tar::EntryType::file(), b"placeholder", 1);
    raw.write_all(&[b'x'; 513]).unwrap();
    padding(raw.as_file_mut(), 513);
    entry(raw.as_file_mut(), tar::EntryType::file(), b"next", b"y");
    finish(&mut raw);
    let result = admitted(&raw);
    assert_eq!(result.members.len(), 2);
    assert_eq!(span(&result, result.members[0].path), b"actual");
    assert_eq!(result.members[0].length, 513);
    assert_eq!(payload(&result, &result.members[0]), [b'x'; 513]);
    assert_eq!(span(&result, result.members[1].path), b"global");
    assert_eq!(payload(&result, &result.members[1]), b"y");
}

#[test]
fn consecutive_extensions_apply_outer_values_after_inner_and_global_long_names_interact() {
    let mut raw = NamedTempFile::new().unwrap();
    pax(raw.as_file_mut(), &[(b"path", b"outer")], false);
    pax(raw.as_file_mut(), &[(b"path", b"inner")], false);
    entry(raw.as_file_mut(), tar::EntryType::file(), b"base", b"a");
    pax(raw.as_file_mut(), &[(b"path", b"global")], true);
    entry(
        raw.as_file_mut(),
        tar::EntryType::new(b'L'),
        b"././@LongLink",
        b"long-name\0",
    );
    entry(raw.as_file_mut(), tar::EntryType::file(), b"base", b"b");
    entry(raw.as_file_mut(), tar::EntryType::file(), b"base", b"c");
    finish(&mut raw);
    let result = admitted(&raw);
    assert_eq!(result.members.len(), 3);
    assert_eq!(span(&result, result.members[0].path), b"outer");
    assert_eq!(span(&result, result.members[1].path), b"long-name");
    assert_eq!(span(&result, result.members[2].path), b"global");
}

#[test]
fn duplicate_order_and_preceding_hardlink_to_symlink_are_preserved() {
    let mut raw = NamedTempFile::new().unwrap();
    entry(raw.as_file_mut(), tar::EntryType::file(), b"repeat", b"old");
    entry(raw.as_file_mut(), tar::EntryType::file(), b"repeat", b"new");
    entry(
        raw.as_file_mut(),
        tar::EntryType::new(b'K'),
        b"././@LongLink",
        b"repeat\0",
    );
    entry(raw.as_file_mut(), tar::EntryType::symlink(), b"soft", b"");
    entry(
        raw.as_file_mut(),
        tar::EntryType::new(b'K'),
        b"././@LongLink",
        b"soft\0",
    );
    entry(raw.as_file_mut(), tar::EntryType::hard_link(), b"hard", b"");
    finish(&mut raw);
    let result = admitted(&raw);
    assert_eq!(result.members.len(), 4);
    assert_eq!(span(&result, result.members[0].path), b"repeat");
    assert_eq!(span(&result, result.members[1].path), b"repeat");
    assert_eq!(payload(&result, &result.members[0]), b"old");
    assert_eq!(payload(&result, &result.members[1]), b"new");
    assert_eq!(result.members[3].kind, MemberKind::Symlink);
    assert_eq!(payload(&result, &result.members[3]), b"repeat");
    assert_eq!(
        span(&result, result.members[3].hardlink_target.unwrap()),
        b"soft"
    );
}

#[test]
fn gnu_long_name_and_link_values_stay_disk_backed_without_path_or_inventory_quota() {
    let mut raw = NamedTempFile::new().unwrap();
    let mut name = b"./".to_vec();
    for _ in 0..3000 {
        name.extend_from_slice(b"nested/");
    }
    name.extend_from_slice(b"raw-\xff");
    let mut terminated = name.clone();
    terminated.push(0);
    entry(
        raw.as_file_mut(),
        tar::EntryType::new(b'L'),
        b"././@LongLink",
        &terminated,
    );
    entry(
        raw.as_file_mut(),
        tar::EntryType::file(),
        b"placeholder",
        b"x",
    );
    entry(
        raw.as_file_mut(),
        tar::EntryType::new(b'K'),
        b"././@LongLink",
        b"/absolute/../raw-\xff\0",
    );
    entry(
        raw.as_file_mut(),
        tar::EntryType::symlink(),
        b"long-link",
        b"",
    );
    for index in 0..4100 {
        entry(
            raw.as_file_mut(),
            tar::EntryType::file(),
            format!("file-{index}").as_bytes(),
            b"",
        );
    }
    finish(&mut raw);
    let result = admitted(&raw);
    assert_eq!(result.members.len(), 4102);
    assert_eq!(span(&result, result.members[0].raw_path), name);
    assert_eq!(span(&result, result.members[0].path), name[2..]);
    assert_eq!(
        payload(&result, &result.members[1]),
        b"/absolute/../raw-\xff"
    );
}

#[test]
fn huge_unknown_pax_value_is_streamed_and_not_retained_in_name_index() {
    let mut raw = NamedTempFile::new().unwrap();
    let value_length = 2 * 1024 * 1024u64;
    let key = b"vendor.unneeded";
    let mut length = value_length + key.len() as u64 + 4;
    loop {
        let next = length.to_string().len() as u64 + 1 + key.len() as u64 + 1 + value_length + 1;
        if next == length {
            break;
        }
        length = next;
    }
    append_header(raw.as_file_mut(), tar::EntryType::new(b'x'), b"pax", length);
    write!(raw, "{length} ").unwrap();
    raw.write_all(key).unwrap();
    raw.write_all(b"=").unwrap();
    let block = [b'z'; CHUNK];
    let mut remaining = value_length;
    while remaining > 0 {
        let count = remaining.min(CHUNK as u64) as usize;
        raw.write_all(&block[..count]).unwrap();
        remaining -= count as u64;
    }
    raw.write_all(b"\n").unwrap();
    padding(raw.as_file_mut(), length);
    entry(raw.as_file_mut(), tar::EntryType::file(), b"file", b"x");
    finish(&mut raw);
    let result = admitted(&raw);
    assert_eq!(payload(&result, &result.members[0]), b"x");
    assert!(result.names.reader().unwrap().length().unwrap() < 100);
    assert!(result.raw_length > value_length);
}

fn sparse_pax(raw: &mut NamedTempFile, version: u8) {
    let mut fields: Vec<(&[u8], &[u8])> = vec![
        (b"GNU.sparse.name", b"./sparse"),
        (b"GNU.sparse.realsize", b"10"),
    ];
    if version == 0 {
        fields.extend([
            (b"GNU.sparse.size".as_slice(), b"10".as_slice()),
            (b"GNU.sparse.offset", b"2"),
            (b"GNU.sparse.numbytes", b"2"),
            (b"GNU.sparse.offset", b"8"),
            (b"GNU.sparse.numbytes", b"2"),
        ]);
    }
    if version == 1 {
        fields.push((b"GNU.sparse.map", b"2,2,8,2"));
    }
    if version == 2 {
        fields.extend([
            (b"GNU.sparse.major".as_slice(), b"1".as_slice()),
            (b"GNU.sparse.minor", b"0"),
        ]);
    }
    pax(raw.as_file_mut(), &fields, false);
    if version == 2 {
        append_header(
            raw.as_file_mut(),
            tar::EntryType::file(),
            b"placeholder",
            516,
        );
        raw.write_all(b"2\n2\n2\n8\n2\n").unwrap();
        raw.write_all(&[0; 502]).unwrap();
        raw.write_all(b"abcd").unwrap();
        padding(raw.as_file_mut(), 516);
    } else {
        entry(
            raw.as_file_mut(),
            tar::EntryType::file(),
            b"placeholder",
            b"abcd",
        );
    }
}
#[test]
fn all_three_gnu_pax_sparse_encodings_emit_identical_logical_contents() {
    for version in 0..3 {
        let mut raw = NamedTempFile::new().unwrap();
        sparse_pax(&mut raw, version);
        entry(raw.as_file_mut(), tar::EntryType::file(), b"after", b"tail");
        finish(&mut raw);
        let result = admitted(&raw);
        assert_eq!(result.members.len(), 2, "version {version}");
        assert_eq!(span(&result, result.members[0].path), b"sparse");
        assert_eq!(
            payload(&result, &result.members[0]),
            b"\0\0ab\0\0\0\0cd",
            "version {version}"
        );
        let digest: [u8; 32] = Sha256::digest(b"\0\0ab\0\0\0\0cd").into();
        assert_eq!(result.members[0].sha256, digest);
        assert_eq!(payload(&result, &result.members[1]), b"tail");
    }
}

#[test]
fn old_gnu_continuation_blocks_and_trailing_holes_do_not_shift_next_header() {
    let mut raw = NamedTempFile::new().unwrap();
    let mut header = tar::Header::new_gnu();
    header.set_path("sparse").unwrap();
    header.set_entry_type(tar::EntryType::new(b'S'));
    header.set_mode(0o640);
    header.set_size(4);
    let gnu = header.as_gnu_mut().unwrap();
    gnu.set_real_size(8192);
    gnu.set_is_extended(true);
    gnu.sparse[0].set_offset(2);
    gnu.sparse[0].set_length(2);
    header.set_cksum();
    raw.write_all(header.as_bytes()).unwrap();
    let mut extension = tar::GnuExtSparseHeader::new();
    extension.sparse_mut()[0].set_offset(4096);
    extension.sparse_mut()[0].set_length(2);
    raw.write_all(extension.as_bytes()).unwrap();
    raw.write_all(b"abcd").unwrap();
    padding(raw.as_file_mut(), 4);
    entry(raw.as_file_mut(), tar::EntryType::file(), b"after", b"tail");
    finish(&mut raw);
    let result = admitted(&raw);
    let bytes = payload(&result, &result.members[0]);
    assert_eq!(bytes.len(), 8192);
    assert_eq!(&bytes[2..4], b"ab");
    assert_eq!(&bytes[4096..4098], b"cd");
    assert!(
        bytes[..2]
            .iter()
            .chain(bytes[4..4096].iter())
            .chain(bytes[4098..].iter())
            .all(|byte| *byte == 0)
    );
    assert_eq!(payload(&result, &result.members[1]), b"tail");
}

#[test]
fn sparse_holes_do_not_require_dense_output_writes() {
    let mut raw = NamedTempFile::new().unwrap();
    pax(
        raw.as_file_mut(),
        &[(b"GNU.sparse.size", b"1048576")],
        false,
    );
    entry(raw.as_file_mut(), tar::EntryType::file(), b"holes", b"");
    finish(&mut raw);
    let result = admitted(&raw);
    assert_eq!(result.members[0].length, 1024 * 1024);
    #[cfg(unix)]
    {
        assert!(result.payloads.reader().unwrap().allocated_bytes().unwrap() < 1024 * 1024);
    }
}

#[test]
fn malformed_pax_checksum_sizes_maps_paths_and_capture_identity_fail_closed() {
    for record in [
        b"4 x=\n".as_slice(),
        b"999 path=x\n",
        b"11 path=x!",
        b"18446744073709551616 x=y\n",
        b"8 path=\n",
    ] {
        let mut raw = NamedTempFile::new().unwrap();
        entry(raw.as_file_mut(), tar::EntryType::new(b'x'), b"pax", record);
        entry(raw.as_file_mut(), tar::EntryType::file(), b"file", b"x");
        finish(&mut raw);
        let (hash, length) = identity(&raw);
        assert!(
            normalize(raw.as_file(), hash, length, &mut || Ok(())).is_err(),
            "{record:?}"
        );
    }
    for path in [
        b"/absolute".as_slice(),
        b"../escape",
        b"a/../escape",
        b"name\0hidden",
    ] {
        let mut raw = NamedTempFile::new().unwrap();
        pax(raw.as_file_mut(), &[(b"path", path)], false);
        entry(raw.as_file_mut(), tar::EntryType::file(), b"file", b"x");
        finish(&mut raw);
        let (hash, length) = identity(&raw);
        assert!(normalize(raw.as_file(), hash, length, &mut || Ok(())).is_err());
    }
    for map in [
        b"2,3,4,1".as_slice(),
        b"9,2",
        b"2",
        b"2,2,",
        b"18446744073709551616,1",
    ] {
        let mut raw = NamedTempFile::new().unwrap();
        pax(
            raw.as_file_mut(),
            &[(b"GNU.sparse.realsize", b"10"), (b"GNU.sparse.map", map)],
            false,
        );
        entry(raw.as_file_mut(), tar::EntryType::file(), b"file", b"abcd");
        finish(&mut raw);
        let (hash, length) = identity(&raw);
        assert!(normalize(raw.as_file(), hash, length, &mut || Ok(())).is_err());
    }
    let mut raw = NamedTempFile::new().unwrap();
    entry(raw.as_file_mut(), tar::EntryType::file(), b"file", b"x");
    finish(&mut raw);
    let (hash, length) = identity(&raw);
    assert!(normalize(raw.as_file(), [0; 32], length, &mut || Ok(())).is_err());
    assert!(normalize(raw.as_file(), hash, length + 1, &mut || Ok(())).is_err());
    raw.as_file_mut().seek(SeekFrom::Start(0)).unwrap();
    raw.write_all(b"!").unwrap();
    let (hash, length) = identity(&raw);
    assert!(normalize(raw.as_file(), hash, length, &mut || Ok(())).is_err());
}

#[test]
fn dangling_extensions_forward_links_truncation_and_hidden_trailing_members_fail() {
    for kind in [
        tar::EntryType::new(b'L'),
        tar::EntryType::new(b'K'),
        tar::EntryType::new(b'x'),
        tar::EntryType::new(b'g'),
    ] {
        let mut raw = NamedTempFile::new().unwrap();
        let value = if kind.is_gnu_longname() || kind.is_gnu_longlink() {
            b"name\0".to_vec()
        } else {
            record(b"path", b"name")
        };
        entry(raw.as_file_mut(), kind, b"extension", &value);
        finish(&mut raw);
        let (hash, length) = identity(&raw);
        assert!(normalize(raw.as_file(), hash, length, &mut || Ok(())).is_err());
    }
    let mut raw = NamedTempFile::new().unwrap();
    let mut header = tar::Header::new_gnu();
    header.set_path("forward").unwrap();
    header.set_link_name("later").unwrap();
    header.set_entry_type(tar::EntryType::hard_link());
    header.set_size(0);
    header.set_cksum();
    raw.write_all(header.as_bytes()).unwrap();
    entry(raw.as_file_mut(), tar::EntryType::file(), b"later", b"x");
    finish(&mut raw);
    let (hash, length) = identity(&raw);
    assert!(normalize(raw.as_file(), hash, length, &mut || Ok(())).is_err());
    let mut raw = NamedTempFile::new().unwrap();
    append_header(raw.as_file_mut(), tar::EntryType::file(), b"truncated", 100);
    raw.write_all(b"short").unwrap();
    let (hash, length) = identity(&raw);
    assert!(normalize(raw.as_file(), hash, length, &mut || Ok(())).is_err());
    let mut raw = NamedTempFile::new().unwrap();
    finish(&mut raw);
    entry(raw.as_file_mut(), tar::EntryType::file(), b"hidden", b"x");
    let (hash, length) = identity(&raw);
    assert!(normalize(raw.as_file(), hash, length, &mut || Ok(())).is_err());
}

#[test]
fn regular_payload_beyond_64_mib_is_disk_backed_without_an_envelope_cap() {
    let mut raw = NamedTempFile::new().unwrap();
    let length = 64 * 1024 * 1024 + 1u64;
    append_header(raw.as_file_mut(), tar::EntryType::file(), b"large", length);
    let block = [0xabu8; CHUNK];
    let mut remaining = length;
    let mut hash = Sha256::new();
    while remaining > 0 {
        let count = remaining.min(CHUNK as u64) as usize;
        raw.write_all(&block[..count]).unwrap();
        hash.update(&block[..count]);
        remaining -= count as u64;
    }
    padding(raw.as_file_mut(), length);
    finish(&mut raw);
    let expected: [u8; 32] = hash.finalize().into();
    let result = admitted(&raw);
    assert_eq!(result.members.len(), 1);
    assert_eq!(result.members[0].length, length);
    assert_eq!(result.members[0].sha256, expected);
    let mut file = result.payloads.reader().unwrap();
    let mut buffer = [0; CHUNK];
    let mut actual = 0u64;
    loop {
        let count = file.read(&mut buffer).unwrap();
        if count == 0 {
            break;
        }
        assert!(buffer[..count].iter().all(|byte| *byte == 0xab));
        actual += count as u64;
    }
    assert_eq!(actual, length);
}

#[test]
fn sparse_map_framing_controls_and_library_errors_do_not_disclose_header_names() {
    let mut raw = NamedTempFile::new().unwrap();
    pax(
        raw.as_file_mut(),
        &[(b"GNU.sparse.size", b"10"), (b"GNU.sparse.offset", b"2")],
        false,
    );
    entry(raw.as_file_mut(), tar::EntryType::file(), b"file", b"ab");
    finish(&mut raw);
    let (hash, length) = identity(&raw);
    assert!(normalize(raw.as_file(), hash, length, &mut || Ok(())).is_err());
    for body in [b"1\n2\n".as_slice(), b"18446744073709551616\n", b"1\n2\n2"] {
        let mut raw = NamedTempFile::new().unwrap();
        pax(
            raw.as_file_mut(),
            &[
                (b"GNU.sparse.major", b"1"),
                (b"GNU.sparse.minor", b"0"),
                (b"GNU.sparse.realsize", b"10"),
            ],
            false,
        );
        entry(raw.as_file_mut(), tar::EntryType::file(), b"file", body);
        finish(&mut raw);
        let (hash, length) = identity(&raw);
        assert!(normalize(raw.as_file(), hash, length, &mut || Ok(())).is_err());
    }
    let mut raw = NamedTempFile::new().unwrap();
    let mut header = tar::Header::new_gnu();
    header.set_path("private-header-canary").unwrap();
    header.set_entry_type(tar::EntryType::file());
    header.set_size(0);
    header.as_mut_bytes()[100..108].copy_from_slice(b"invalid!");
    header.set_cksum();
    raw.write_all(header.as_bytes()).unwrap();
    finish(&mut raw);
    let (hash, length) = identity(&raw);
    let error = normalize(raw.as_file(), hash, length, &mut || Ok(()))
        .err()
        .unwrap();
    assert!(!error.to_string().contains("private-header-canary"));
    assert!(!error.to_string().contains("invalid!"));
}

#[test]
fn caller_cancellation_is_checked_during_capture_and_hole_hashing() {
    let mut baseline = NamedTempFile::new().unwrap();
    pax(baseline.as_file_mut(), &[(b"GNU.sparse.size", b"0")], false);
    entry(
        baseline.as_file_mut(),
        tar::EntryType::file(),
        b"holes",
        b"",
    );
    finish(&mut baseline);
    let (hash, length) = identity(&baseline);
    let mut ordinary_checks = 0;
    normalize(baseline.as_file(), hash, length, &mut || {
        ordinary_checks += 1;
        Ok(())
    })
    .unwrap();
    let mut raw = NamedTempFile::new().unwrap();
    pax(
        raw.as_file_mut(),
        &[(b"GNU.sparse.size", b"1048576")],
        false,
    );
    entry(raw.as_file_mut(), tar::EntryType::file(), b"holes", b"");
    finish(&mut raw);
    let (hash, length) = identity(&raw);
    let mut checks = 0;
    let error = normalize(raw.as_file(), hash, length, &mut || {
        checks += 1;
        if checks >= ordinary_checks {
            Err(io::ErrorKind::Interrupted.into())
        } else {
            Ok(())
        }
    })
    .err()
    .unwrap();
    assert_eq!(error.kind(), io::ErrorKind::Other);
    assert_eq!(checks, ordinary_checks);
    let mut checks = 0;
    let error = normalize(raw.as_file(), hash, length, &mut || {
        checks += 1;
        if checks == 2 {
            Err(io::ErrorKind::Interrupted.into())
        } else {
            Ok(())
        }
    })
    .err()
    .unwrap();
    assert_eq!(error.kind(), io::ErrorKind::Other);
    assert_eq!(checks, 2, "read_exact must not retry caller cancellation");
}
