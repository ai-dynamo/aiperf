// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Prints the schema, row-group count and per-column byte ranges, value counts
//! and statistics of the dry-run streaming parquet fixture, decoding the footer
//! metadata by hand.
use std::fs::File;
use std::io::Read;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut file = File::open("crates/aiperf/fixtures/dry_run/streaming/000-a.parquet")?;
    let mut buffer = Vec::new();
    file.read_to_end(&mut buffer)?;

    // Read the footer to get metadata length
    let footer_offset = buffer.len().saturating_sub(8);
    let tail: &[u8; 8] = buffer[footer_offset..].try_into()?;
    let footer = parquet::file::metadata::FooterTail::try_new(tail)?;
    let metadata_length = footer.metadata_length();
    let metadata_offset = footer_offset.saturating_sub(metadata_length);
    let metadata_bytes = &buffer[metadata_offset..footer_offset];

    let metadata = parquet::file::metadata::ParquetMetaDataReader::decode_metadata(metadata_bytes)?;

    println!("Schema: {:?}", metadata.file_metadata().schema_descr());
    println!("Num row groups: {}", metadata.num_row_groups());

    for i in 0..metadata.num_row_groups() {
        let rg = metadata.row_group(i);
        println!("Row group {}: {} rows", i, rg.num_rows());
        for col in rg.columns() {
            println!(
                "  Column: byte_range={:?}, num_values={:?}, stats={:?}",
                col.byte_range(),
                col.num_values(),
                col.statistics()
            );
        }
    }
    Ok(())
}
