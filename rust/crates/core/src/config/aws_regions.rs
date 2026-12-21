// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Region-to-DNS-suffix mapping for deriving AWS service hostnames.
//!
//! Uses the reference region-to-suffix mapping (ai-dynamo/aiperf @ 80662af4). Python resolves the suffix from
//! the installed botocore partition table when importable, falling back to the
//! China/commercial rule otherwise — an environment-dependent behavior. Native
//! AIPerf pins the table statically to Python AIPerf's locked dependency
//! (botocore 1.40.61, `uv.lock:587-588`): native matches the
//! locked-dependency oracle for every region the table knows.

/// One botocore partition entry: its DNS suffix, its region regex, and the
/// regions the table lists explicitly.
struct Partition {
    dns_suffix: &'static str,
    region_regex: &'static str,
    regions: &'static [&'static str],
}

/// botocore 1.40.61 `endpoints.json` partitions, in evaluation order.
static PARTITIONS: &[Partition] = &[
    Partition {
        dns_suffix: "amazonaws.com",
        region_regex: r"^(us|eu|ap|sa|ca|me|af|il|mx)\-\w+\-\d+$",
        regions: &[
            "af-south-1",
            "ap-east-1",
            "ap-east-2",
            "ap-northeast-1",
            "ap-northeast-2",
            "ap-northeast-3",
            "ap-south-1",
            "ap-south-2",
            "ap-southeast-1",
            "ap-southeast-2",
            "ap-southeast-3",
            "ap-southeast-4",
            "ap-southeast-5",
            "ap-southeast-6",
            "ap-southeast-7",
            "ca-central-1",
            "ca-west-1",
            "eu-central-1",
            "eu-central-2",
            "eu-north-1",
            "eu-south-1",
            "eu-south-2",
            "eu-west-1",
            "eu-west-2",
            "eu-west-3",
            "il-central-1",
            "me-central-1",
            "me-south-1",
            "mx-central-1",
            "sa-east-1",
            "us-east-1",
            "us-east-2",
            "us-west-1",
            "us-west-2",
        ],
    },
    Partition {
        dns_suffix: "amazonaws.com.cn",
        region_regex: r"^cn\-\w+\-\d+$",
        regions: &["cn-north-1", "cn-northwest-1"],
    },
    Partition {
        dns_suffix: "amazonaws.com",
        region_regex: r"^us\-gov\-\w+\-\d+$",
        regions: &["us-gov-east-1", "us-gov-west-1"],
    },
    Partition {
        dns_suffix: "c2s.ic.gov",
        region_regex: r"^us\-iso\-\w+\-\d+$",
        regions: &["us-iso-east-1", "us-iso-west-1"],
    },
    Partition {
        dns_suffix: "sc2s.sgov.gov",
        region_regex: r"^us\-isob\-\w+\-\d+$",
        regions: &["us-isob-east-1", "us-isob-west-1"],
    },
    Partition {
        dns_suffix: "cloud.adc-e.uk",
        region_regex: r"^eu\-isoe\-\w+\-\d+$",
        regions: &["eu-isoe-west-1"],
    },
    Partition {
        dns_suffix: "csp.hci.ic.gov",
        region_regex: r"^us\-isof\-\w+\-\d+$",
        regions: &["us-isof-east-1", "us-isof-south-1"],
    },
    Partition {
        dns_suffix: "amazonaws.eu",
        region_regex: r"^eusc\-(de)\-\w+\-\d+$",
        regions: &["eusc-de-east-1"],
    },
];

/// Whether `region` has the shape of an AWS region id, e.g. `us-west-2`.
///
/// Ports the oracle's `_REGION_ID` fullmatch: `[A-Za-z]+(-[A-Za-z]+)+-[0-9]+`
/// with explicit ASCII ranges rather than a case-insensitive flag, so no
/// non-ASCII letter case-folds into the set. Checked before a region is
/// spliced into a hostname: it lands between two DNS labels, so anything else
/// could move a SigV4-signed request to a host outside AWS. Only the shape is
/// checked, never membership in a list.
pub fn is_region_id(region: &str) -> bool {
    // [A-Za-z]+ ( - [A-Za-z]+ )+ - [0-9]+
    let (letters, digits) = match region.rsplit_once('-') {
        Some((letters, digits)) => (letters, digits),
        None => return false,
    };
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    let mut segments = letters.split('-');
    if !segments
        .next()
        .is_some_and(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphabetic()))
    {
        return false;
    }
    segments.all(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphabetic()))
        && letters.contains('-')
}

/// The DNS suffix for `region`'s AWS partition.
///
/// Matched the way botocore resolves endpoints: a partition's listed regions
/// first, then its region regex, so a region AWS adds to a known partition
/// resolves before the table lists it. Region matching is case-insensitive
/// (the oracle lowercases first). For a region no partition claims, `cn-`
/// selects the China suffix and everything else falls back to the commercial
/// one rather than failing: a wrong guess is recoverable (pass `--url`) and
/// shows up immediately as a DNS failure.
pub fn dns_suffix(region: &str) -> &'static str {
    let normalized = region.to_ascii_lowercase();
    for partition in PARTITIONS {
        if partition.regions.contains(&normalized.as_str())
            || regex_matches(partition.region_regex, &normalized)
        {
            return partition.dns_suffix;
        }
    }
    if normalized.starts_with("cn-") {
        "amazonaws.com.cn"
    } else {
        "amazonaws.com"
    }
}

/// Evaluate a partition's botocore region regex (`^(us|eu|…)\-\w+\-\d+$`
/// shapes) against a lowercased region id. The `regex` crate is a workspace
/// dependency; the patterns are pinned literals from botocore 1.40.61 and
/// compile once per call, which validation does once per run.
fn regex_matches(regex: &str, region: &str) -> bool {
    crate::literal_regex::literal_regex(regex).is_match(region)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn region_id_shape_matches_the_oracles_fullmatch() {
        for accepted in [
            "us-west-2",
            "eu-central-1",
            "cn-north-1",
            "us-gov-west-1",
            "eusc-de-east-1",
            "US-WEST-2", // case-insensitive shape check
        ] {
            assert!(is_region_id(accepted), "{accepted} is a region id");
        }
        for rejected in [
            "",
            "us-west",
            "us-west-2a",
            "us1-west-2",
            "us-west-2 ",
            " us-west-2",
            "us.west.2",
            "us-west_2",
            "runtime.sagemaker.us-west-2.amazonaws.com",
            "us\u{213a}-west-2", // Kelvin sign must not fold into `k`
            "us-west-2.evil.example",
        ] {
            assert!(!is_region_id(rejected), "{rejected:?} is not a region id");
        }
    }

    #[test]
    fn dns_suffix_matches_botocore_1_40_61_for_every_listed_region() {
        // The full table was generated from the oracle's locked botocore
        // (uv.lock:587-588); spot-pin every partition's listed regions plus
        // the regex-only and fallback rows.
        for (region, suffix) in [
            ("us-west-2", "amazonaws.com"),
            ("af-south-1", "amazonaws.com"),
            ("mx-central-1", "amazonaws.com"),
            ("il-central-1", "amazonaws.com"),
            ("cn-north-1", "amazonaws.com.cn"),
            ("cn-northwest-1", "amazonaws.com.cn"),
            ("us-gov-east-1", "amazonaws.com"),
            ("us-gov-west-1", "amazonaws.com"),
            ("us-iso-east-1", "c2s.ic.gov"),
            ("us-iso-west-1", "c2s.ic.gov"),
            ("us-isob-east-1", "sc2s.sgov.gov"),
            ("us-isob-west-1", "sc2s.sgov.gov"),
            ("eu-isoe-west-1", "cloud.adc-e.uk"),
            ("us-isof-east-1", "csp.hci.ic.gov"),
            ("us-isof-south-1", "csp.hci.ic.gov"),
            ("eusc-de-east-1", "amazonaws.eu"),
        ] {
            assert_eq!(dns_suffix(region), suffix, "{region}");
        }
        // Regex-only rows (not listed): each partition's pattern resolves.
        for (region, suffix) in [
            ("us-cloud-1", "amazonaws.com"),
            ("cn-northwest-9", "amazonaws.com.cn"),
            ("us-gov-central-7", "amazonaws.com"),
            ("us-iso-south-3", "c2s.ic.gov"),
            ("us-isob-north-2", "sc2s.sgov.gov"),
            ("eu-isoe-central-1", "cloud.adc-e.uk"),
            ("us-isof-west-4", "csp.hci.ic.gov"),
            ("eusc-de-west-1", "amazonaws.eu"),
        ] {
            assert_eq!(dns_suffix(region), suffix, "{region} (regex-only)");
        }
        // Region matching is case-insensitive.
        assert_eq!(dns_suffix("US-WEST-2"), "amazonaws.com");
        assert_eq!(dns_suffix("EU-ISOE-WEST-1"), "cloud.adc-e.uk");
        // The fallback: `cn-` selects China, everything else commercial.
        assert_eq!(dns_suffix("cn-unknown-9"), "amazonaws.com.cn");
        assert_eq!(dns_suffix("unknown-1"), "amazonaws.com");
        assert_eq!(dns_suffix("xx"), "amazonaws.com");
    }
}
