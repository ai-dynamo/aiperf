// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Actual CPython PAX name-order and terminator controls without host extraction.

use super::super::*;
use serde_json::Value;

fn record(key: &[u8], value: &[u8]) -> Vec<u8> {
    let mut field = Vec::new();
    field.extend_from_slice(key);
    field.push(b'=');
    field.extend_from_slice(value);
    field.push(b'\n');
    let mut length = field.len() + 2;
    loop {
        let next = field.len() + length.to_string().len() + 1;
        if length == next {
            break;
        }
        length = next;
    }
    let mut result = format!("{length} ").into_bytes();
    result.extend(field);
    result
}

fn append(raw: &mut NamedTempFile, kind: u8, name: &str, body: &[u8]) {
    let mut header = tar::Header::new_gnu();
    header.set_path(name).unwrap();
    header.set_entry_type(tar::EntryType::new(kind));
    header.set_mode(0o644);
    header.set_mtime(0);
    header.set_size(body.len() as u64);
    header.set_cksum();
    raw.write_all(header.as_bytes()).unwrap();
    raw.write_all(body).unwrap();
    raw.write_all(&vec![
        0;
        (BLOCK - body.len() as u64 % BLOCK) as usize
            % BLOCK as usize
    ])
    .unwrap();
}

fn fields(value: &Value) -> Vec<u8> {
    value
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|field| {
            record(
                field[0].as_str().unwrap().as_bytes(),
                field[1].as_str().unwrap().as_bytes(),
            )
        })
        .collect()
}

fn admit(
    raw: &mut NamedTempFile,
    checkpoint: &mut dyn FnMut() -> io::Result<()>,
) -> io::Result<ArchiveInventory> {
    raw.write_all(&[0; 1024]).unwrap();
    raw.flush().unwrap();
    let (hash, length) = identity(raw);
    normalize(raw.as_file(), hash, length, checkpoint)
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

fn span(inventory: &ArchiveInventory, span: ByteSpan) -> Vec<u8> {
    let mut bytes = Vec::new();
    inventory
        .names
        .reader()
        .unwrap()
        .range(span.offset, span.length)
        .unwrap()
        .read_to_end(&mut bytes)
        .unwrap();
    bytes
}

fn hex(value: &str) -> Vec<u8> {
    value
        .as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
        .collect()
}

fn append_padding_case(raw: &mut NamedTempFile, case: &Value) {
    let body = NamedTempFile::new().unwrap();
    {
        let mut output = BufWriter::with_capacity(CHUNK, body.as_file());
        for field in case["fields"].as_array().unwrap() {
            let key = field["key"].as_str().unwrap();
            let literal = field["value"].as_str();
            let count = literal.map_or_else(
                || field["repeat_count"].as_u64().unwrap(),
                |value| value.len() as u64,
            );
            let payload = key.len() as u64 + count + 2;
            let mut length = payload + 2;
            loop {
                let next = payload + length.to_string().len() as u64 + 1;
                if length == next {
                    break;
                }
                length = next;
            }
            write!(output, "{length} {key}=").unwrap();
            if let Some(value) = literal {
                output.write_all(value.as_bytes()).unwrap();
            } else {
                let byte = u8::try_from(field["repeat_byte"].as_u64().unwrap()).unwrap();
                assert_eq!(
                    io::copy(&mut io::repeat(byte).take(count), &mut output).unwrap(),
                    count
                );
            }
            output.write_all(b"\n").unwrap();
        }
        for pair in case["tail_hex"]
            .as_str()
            .unwrap()
            .as_bytes()
            .as_chunks::<2>()
            .0
            .iter()
        {
            let byte = u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap();
            output.write_all(&[byte]).unwrap();
        }
        output.flush().unwrap();
    }
    let declared = case["declared_length"].as_u64().unwrap();
    let physical = rounded(declared).unwrap();
    body.as_file().set_len(physical).unwrap();
    let mut header = tar::Header::new_gnu();
    header.set_path("pax").unwrap();
    header.set_entry_type(tar::EntryType::new(if case["global"].as_bool().unwrap() {
        b'g'
    } else {
        b'x'
    }));
    header.set_mode(0o644);
    header.set_mtime(0);
    header.set_size(declared);
    header.set_cksum();
    raw.write_all(header.as_bytes()).unwrap();
    assert_eq!(
        io::copy(
            &mut body.reopen().unwrap().take(physical),
            raw.as_file_mut()
        )
        .unwrap(),
        physical
    );
}

#[test]
fn rounded_padding_records_and_errors_match_actual_python_313() {
    let fixture: Value = serde_json::from_slice(include_bytes!(
        "../../../../../tests/runs/fixtures/artifact_pax_padding_python313.json"
    ))
    .unwrap();
    assert_eq!(fixture["python"], "3.13.12");
    for case in fixture["cases"].as_array().unwrap() {
        let mut raw = NamedTempFile::new().unwrap();
        append_padding_case(&mut raw, case);
        append(&mut raw, b'0', "base", b"A");
        append(&mut raw, b'0', "after", b"Z");
        let mut checks = 0;
        let result = admit(&mut raw, &mut || {
            checks += 1;
            Ok(())
        });
        if case["error"].is_string() {
            assert!(result.is_err(), "{case}");
            continue;
        }
        let inventory = result.unwrap_or_else(|error| panic!("{}: {error}", case["name"]));
        let expected = case["members"].as_array().unwrap();
        assert_eq!(inventory.members.len(), expected.len());
        for (member, expected) in inventory.members.iter().zip(expected) {
            assert_eq!(
                span(&inventory, member.raw_path),
                hex(expected["name_hex"].as_str().unwrap()),
                "{case}"
            );
            let expected_body = hex(expected["body_hex"].as_str().unwrap());
            assert_eq!(member.length, expected_body.len() as u64);
            let mut actual = [0];
            inventory
                .payloads
                .reader()
                .unwrap()
                .range(member.payload_offset, member.length)
                .unwrap()
                .read_exact(&mut actual)
                .unwrap();
            assert_eq!(actual.as_slice(), expected_body.as_slice());
            if let Some(time) = expected["original_pax_mtime_hex"].as_str() {
                assert_eq!(
                    span(&inventory, member.mtime.unwrap().span().unwrap()),
                    hex(time)
                );
            } else {
                assert!(matches!(
                    member.mtime,
                    Some(crate::runs::trial::ArtifactMtime::Header { .. })
                ));
            }
        }
        assert!(checks > 0);
    }
}

#[test]
fn ignored_physical_pax_padding_remains_bound_to_original_raw_identity() {
    let fixture: Value = serde_json::from_slice(include_bytes!(
        "../../../../../tests/runs/fixtures/artifact_pax_padding_python313.json"
    ))
    .unwrap();
    let case = fixture["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == "padding_record_after_nul_ignored")
        .unwrap();
    let mut raw = NamedTempFile::new().unwrap();
    append_padding_case(&mut raw, case);
    append(&mut raw, b'0', "base", b"A");
    let inventory = admit(&mut raw, &mut || Ok(())).unwrap();
    let (hash, length) = identity(&raw);
    assert_eq!(span(&inventory, inventory.members[0].raw_path), b"declared");
    raw.seek(SeekFrom::Start(
        BLOCK + case["declared_length"].as_u64().unwrap() + 1,
    ))
    .unwrap();
    raw.write_all(b"X").unwrap();
    raw.flush().unwrap();
    assert!(normalize(raw.as_file(), hash, length, &mut || Ok(())).is_err());
}

#[test]
fn name_precedence_and_nul_tails_match_actual_python_313_oracle() {
    let fixture: Value = serde_json::from_slice(include_bytes!(
        "../../../../../tests/runs/fixtures/artifact_pax_python313.json"
    ))
    .unwrap();
    assert_eq!(fixture["python"], "3.13.12");
    for case in fixture["cases"].as_array().unwrap() {
        let mut raw = NamedTempFile::new().unwrap();
        if let Some(extensions) = case["extensions"].as_array() {
            for extension in extensions {
                append(
                    &mut raw,
                    if extension["global"].as_bool().unwrap() {
                        b'g'
                    } else {
                        b'x'
                    },
                    "base",
                    &fields(&extension["fields"]),
                );
            }
        } else {
            let mut body = fields(&case["fields"]);
            for pair in case["tail_hex"]
                .as_str()
                .unwrap()
                .as_bytes()
                .as_chunks::<2>()
                .0
                .iter()
            {
                body.push(u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap());
            }
            append(&mut raw, b'x', "base", &body);
        }
        append(&mut raw, b'0', "base", b"");
        let result = admit(&mut raw, &mut || Ok(()));
        if case["error"].is_string() {
            assert!(result.is_err(), "{case}");
            continue;
        }
        let inventory = result.unwrap_or_else(|error| panic!("{case}: {error}"));
        assert_eq!(inventory.members.len(), 1);
        let expected = case["members"][0]["name"].as_str().unwrap().as_bytes();
        assert_eq!(
            span(&inventory, inventory.members[0].raw_path),
            expected,
            "{case}"
        );
        assert_eq!(
            span(&inventory, inventory.members[0].path),
            expected,
            "{case}"
        );
    }
}

#[test]
fn ignored_nonzero_nul_tail_crosses_chunks_and_keeps_following_body_and_identity() {
    let mut raw = NamedTempFile::new().unwrap();
    let mut body = record(b"path", b"first");
    body.push(0);
    body.extend(vec![b'!'; CHUNK * 4 + 19]);
    body.extend(record(b"path", b"ignored"));
    append(&mut raw, b'x', "base", &body);
    append(&mut raw, b'0', "base", b"payload");
    let mut checks = 0;
    let inventory = admit(&mut raw, &mut || {
        checks += 1;
        Ok(())
    })
    .unwrap();
    assert_eq!(span(&inventory, inventory.members[0].raw_path), b"first");
    let mut bytes = Vec::new();
    inventory
        .payloads
        .reader()
        .unwrap()
        .read_to_end(&mut bytes)
        .unwrap();
    assert_eq!(bytes, b"payload");
    assert!(checks > 4);
}
