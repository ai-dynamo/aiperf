// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pins for the recorder's shutdown summary and request-id handling:
//! - out-of-vocab prompt token ids must not panic the shutdown summary;
//!   the `<id=N>` placeholder is emitted exactly as the oracle does.
//! - summary `stdev` is bit-identical to CPython `statistics.stdev`
//!   PAST the u128 staging cliff (the candidate path, not an approximation).
//! - `frequencies` key order and `entropy_bits` follow first-encounter
//!   order, deterministically, matching the oracle's Counter iteration.
//! - `/v1/messages` error injection fires before the version-header 400
//!   (the oracle's `@with_error_injection` wraps the handler).
//! - `/v1/responses` shares one request id between the record and the
//!   served response.
//!
//! NOTE: rows containing a literal special token are RECORDED, not dropped:
//! the oracle's `_TiktokenAdapter.encode` path uses
//! `allowed_special="all"`. The pin lives
//! in `recorder_summary_edge_pins.rs::literal_special_token_rows_are_recorded`.

use std::net::SocketAddr;
use std::sync::Arc;

use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_mock_server::MockServerConfig;
use aiperf_mock_server::request::recorder::RequestRecorder;
use serde_json::{Value, json};

fn temp_path(name: &str) -> String {
    let dir = std::env::temp_dir().join(format!("aiperf-gate1-test-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join("requests.jsonl").to_string_lossy().into_owned()
}

async fn spawn_with_recorder(
    cfg: MockServerConfig,
    recorder: Arc<RequestRecorder>,
) -> (SocketAddr, tokio::task::JoinHandle<()>) {
    let cfg = cfg.apply_flags();
    crate::in_process::serve(
        aiperf_mock_server::app::build_state_with_recorder(cfg, Some(recorder))
            .expect("mock-server state builds"),
    )
    .await
}

async fn spawn_server(cfg: MockServerConfig) -> (SocketAddr, tokio::task::JoinHandle<()>) {
    let cfg = cfg.apply_flags();
    crate::in_process::serve(
        aiperf_mock_server::app::build_state(cfg).expect("mock-server state builds"),
    )
    .await
}

fn builtin_recorder(path: &str) -> Arc<RequestRecorder> {
    let tokenizer: Arc<dyn TextTokenizer> = Arc::new(TiktokenTokenizer::builtin());
    Arc::new(RequestRecorder::open(path, tokenizer, false).unwrap())
}

#[tokio::test]
async fn out_of_vocab_prompt_ids_do_not_panic_the_summary() {
    // Completion id arrays are a supported contract; a bogus id must not
    // kill the shutdown summary (the oracle emits `<id=N>`).
    let path = temp_path("m1-oov");
    let recorder = builtin_recorder(&path);
    let (addr, _handle) = spawn_with_recorder(MockServerConfig::default(), recorder.clone()).await;
    let client = reqwest::Client::new();
    let resp = client
        .post(format!("http://{addr}/v1/completions"))
        .json(&json!({"model": "m", "prompt": [4_000_000_000_u64], "max_tokens": 1}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    drop(client);

    let record: Value = serde_json::from_str(
        std::fs::read_to_string(&path)
            .unwrap()
            .lines()
            .next()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(record["isl"], json!(1));
    assert_eq!(record["tokenization_mode"], json!("prompt_token_ids"));

    // This call must not panic inside the tokenizer decode.
    recorder.close();
    let summary: Value = serde_json::from_str(
        &std::fs::read_to_string(format!("{path}.summary.json"))
            .expect("summary must be written even with out-of-vocab ids"),
    )
    .unwrap();
    let top = &summary["per_endpoint"]["/v1/completions"]["vocab_distribution"]["top_tokens"];
    assert_eq!(
        top[0],
        json!({"id": 4_000_000_000_u64, "text": "<id=4000000000>", "count": 1}),
        "the oracle's placeholder for undecodable ids: {top}"
    );
}

#[tokio::test]
async fn malformed_utf8_prompt_ids_render_replacement_text_in_the_summary() {
    // o200k id 94 is the known token byte 0xA1, invalid as standalone UTF-8.
    let tokenizer = TiktokenTokenizer::builtin();
    assert!(tokenizer.decode(&[94]).is_err());
    assert_eq!(tokenizer.decode_lossy(&[94]).unwrap(), "\u{FFFD}");

    let path = temp_path("m1-lossy-utf8");
    let recorder = builtin_recorder(&path);
    let (addr, _handle) = spawn_with_recorder(MockServerConfig::default(), recorder.clone()).await;
    let client = reqwest::Client::new();
    let resp = client
        .post(format!("http://{addr}/v1/completions"))
        .json(&json!({"model": "m", "prompt": [94], "max_tokens": 1}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    drop(client);

    let record: Value = serde_json::from_str(
        std::fs::read_to_string(&path)
            .unwrap()
            .lines()
            .next()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(record["isl"], json!(1));
    assert_eq!(record["tokenization_mode"], json!("prompt_token_ids"));

    recorder.close();
    let summary: Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{path}.summary.json")).unwrap())
            .unwrap();
    let top = &summary["per_endpoint"]["/v1/completions"]["vocab_distribution"]["top_tokens"];
    assert_eq!(
        top[0],
        json!({"id": 94, "text": "\u{FFFD}", "count": 1}),
        "known malformed-UTF-8 bytes render replacement text, not <id=94>: {top}"
    );
}

#[tokio::test]
async fn stdev_is_bit_exact_with_cpython_past_the_staging_cliff() {
    // 900 observations with values up to 10^6 — past the point where the
    // u128 staging overflows (denominator bit-length ≥ 20). The candidate
    // path must still match CPython's `statistics.stdev` exactly.
    let values: Vec<u64> = (0..900_u64)
        .map(|i| ((i * 1_103_515_245) % 999_983) + 12_345)
        .collect();
    let path = temp_path("m2-stdev");
    let recorder = builtin_recorder(&path);
    for (index, value) in values.iter().enumerate() {
        let fingerprint = aiperf_mock_server::request::recorder::OslFingerprint {
            max_tokens: Some(*value),
            ..Default::default()
        };
        recorder.record_ids(
            1_700_000_000.0 + index as f64,
            "/v1/chat/completions",
            &format!("chatcmpl-{index}"),
            "m",
            &[24912],
            "chat_template",
            Some(false),
            &fingerprint,
        );
    }
    recorder.close();
    let summary: Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{path}.summary.json")).unwrap())
            .unwrap();
    let stdev = summary["per_endpoint"]["/v1/chat/completions"]["requested_osl"]["stdev"]
        .as_f64()
        .unwrap();
    // CPython statistics.stdev on this exact dataset (verified 2026-10-10).
    assert_eq!(stdev.to_bits(), 289_184.689_978_691_1_f64.to_bits());
    // NOTE: the naive double-rounded f64 form equals CPython on
    // this dataset, so this pin alone cannot discriminate the exact path
    // from an approximation — it exercises the candidate path past the
    // staging cliff and pins the exact value. The RNE-vs-RTO discrimination
    // lives in `stdev_rounds_to_nearest_even_past_the_staging_cliff` and the
    // in-crate `candidate_sqrt_*` unit pins.
}

#[tokio::test]
async fn frequencies_follow_first_encounter_order() {
    // The frequencies map must iterate in first-seen order (the oracle's
    // Counter), deterministically across processes.
    let path = temp_path("m3-freq");
    let recorder = builtin_recorder(&path);
    // o200k ids 24912 ("hello") then 2375 (" world"), then 24912 twice more.
    recorder.record_ids(
        1_700_000_000.0,
        "/v1/chat/completions",
        "chatcmpl-a",
        "m",
        &[24912, 2375],
        "chat_template",
        Some(false),
        &Default::default(),
    );
    recorder.record_ids(
        1_700_000_001.0,
        "/v1/chat/completions",
        "chatcmpl-b",
        "m",
        &[24912, 24912],
        "chat_template",
        Some(false),
        &Default::default(),
    );
    recorder.close();
    let summary: Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{path}.summary.json")).unwrap())
            .unwrap();
    let frequencies =
        summary["per_endpoint"]["/v1/chat/completions"]["vocab_distribution"]["frequencies"]
            .as_object()
            .unwrap();
    let keys: Vec<&str> = frequencies.keys().map(String::as_str).collect();
    assert_eq!(keys, ["24912", "2375"], "first-encounter order: {keys:?}");

    // Entropy is the first-seen-order fold: counts 24912→3, 2375→1 of 4.
    let entropy =
        summary["per_endpoint"]["/v1/chat/completions"]["vocab_distribution"]["entropy_bits"]
            .as_f64()
            .unwrap();
    let expected = -(0.75_f64) * (0.75_f64).log2() - (0.25_f64) * (0.25_f64).log2();
    let expected = (expected * 10_000.0).round() / 10_000.0;
    assert_eq!(entropy, expected, "entropy folds in first-seen order");
}

#[tokio::test]
async fn messages_error_injection_fires_before_the_version_header_check() {
    // L2: the oracle's `@with_error_injection` wraps the handler, so an armed
    // injection 500s a headerless request where the header check would 400.
    let (addr, _handle) = spawn_server(MockServerConfig {
        error_rate: 100.0,
        random_seed: Some(42),
        ..MockServerConfig::default()
    })
    .await;
    let client = reqwest::Client::new();
    let resp = client
        .post(format!("http://{addr}/v1/messages"))
        .json(&json!({
            "model": "m",
            "max_tokens": 2,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 500, "injection fires before the header 400");
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["detail"], json!("Simulated error (status 500)"));
}

#[tokio::test]
async fn o200k_gap_ids_do_not_panic_the_summary() {
    // M1 residual: o200k has 19 UNASSIGNED gap ids below
    // n_vocab=200019 (199998, 200000..200017). They pass the
    // `id >= vocab_size` guard and panicked decode_lossy at shutdown.
    // The oracle's decode raises KeyError -> `<id=N>`. The decode must be
    // TOTAL for arbitrary u32 ids.
    let path = temp_path("m1-gap");
    let recorder = builtin_recorder(&path);
    let (addr, _handle) = spawn_with_recorder(MockServerConfig::default(), recorder.clone()).await;
    let client = reqwest::Client::new();
    let resp = client
        .post(format!("http://{addr}/v1/completions"))
        .json(&json!({"model": "m", "prompt": [199_998_u64], "max_tokens": 1}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    drop(client);

    // This call must not panic inside tiktoken-rs (patched_tiktoken.rs
    // special_tokens_decoder index) and a summary must be written.
    recorder.close();
    let summary: Value = serde_json::from_str(
        &std::fs::read_to_string(format!("{path}.summary.json"))
            .expect("summary must be written even with o200k gap ids"),
    )
    .unwrap();
    let top = &summary["per_endpoint"]["/v1/completions"]["vocab_distribution"]["top_tokens"];
    assert_eq!(
        top[0],
        json!({"id": 199_998_u64, "text": "<id=199998>", "count": 1}),
        "the oracle's placeholder for gap ids: {top}"
    );
}

/// The RNE discriminator: 533 observations past the staging
/// cliff whose exact root lies between the even neighbor and the bracket
/// midpoint. CPython `statistics.stdev` = 291674.39258484996
/// (bits 0x4111cd699201c34e); the refuted f64-midpoint candidate path
/// returned the odd neighbor one ulp below (0x4111cd699201c34d).
const RNE_DISCRIMINATOR_DATASET: [u64; 533] = [
    117739, 27225, 778572, 289389, 257787, 235053, 147316, 773246, 108473, 710570, 777646, 936518,
    572858, 92161, 620176, 443417, 34326, 32244, 99246, 230258, 244962, 530903, 632262, 28824,
    589508, 209496, 751800, 682453, 736392, 572412, 440898, 232148, 472029, 618889, 292704, 849749,
    912527, 7814, 796667, 845962, 168414, 733052, 444143, 357778, 292369, 164032, 226772, 801581,
    353944, 108175, 98251, 399382, 102414, 377417, 889662, 361663, 634052, 278370, 847335, 46561,
    766179, 482741, 563275, 131889, 968096, 397922, 83627, 579856, 308419, 870693, 660176, 649564,
    929463, 904565, 380201, 606397, 202629, 739797, 73933, 49050, 694384, 239968, 811620, 304445,
    84667, 897865, 245098, 909573, 106907, 399591, 292476, 476435, 667563, 875628, 383554, 171555,
    389162, 373528, 220684, 703729, 280946, 736911, 983153, 717751, 680514, 75870, 639720, 666822,
    180451, 561086, 765544, 257702, 172339, 485714, 398887, 284060, 971342, 672088, 722590, 585004,
    231283, 718870, 341035, 884794, 806635, 814694, 59655, 241174, 862722, 34659, 845151, 331776,
    421651, 281746, 70403, 222231, 958492, 989712, 595731, 919938, 753787, 330963, 223955, 688277,
    524481, 415850, 928657, 959972, 675079, 482141, 150811, 278746, 147413, 259607, 782177, 589637,
    566158, 276504, 784300, 613982, 450245, 942435, 612878, 419801, 380580, 230974, 146051, 535277,
    518488, 96325, 793495, 50405, 903931, 115975, 161265, 658924, 168753, 831555, 714536, 443666,
    626380, 67613, 404457, 401156, 625834, 491785, 555816, 264626, 581099, 903592, 989210, 13038,
    714328, 756731, 121116, 715825, 928767, 564054, 788352, 280786, 806934, 673097, 357699, 117970,
    308757, 456884, 166840, 476763, 4402, 758168, 919398, 755639, 277183, 525902, 799975, 188330,
    533342, 957959, 112579, 913804, 656674, 313942, 883554, 670987, 533323, 639551, 209573, 161263,
    393077, 800550, 170396, 566579, 817449, 968242, 557116, 964110, 1599, 629038, 340902, 513340,
    21422, 118301, 975230, 381612, 922406, 873064, 846964, 323451, 252083, 61738, 253572, 921659,
    595916, 993948, 83582, 90814, 768460, 510597, 856662, 73574, 798549, 559582, 804035, 132869,
    135628, 692798, 499369, 993842, 577510, 174148, 278932, 554306, 915812, 637059, 444692, 223086,
    975036, 566492, 792952, 766388, 724378, 211922, 748581, 327858, 419373, 705314, 682446, 392559,
    460381, 944313, 543717, 474417, 127882, 260947, 236612, 68136, 355508, 23056, 617886, 581828,
    242292, 618024, 231914, 8540, 75441, 743225, 662759, 62733, 241062, 71674, 950401, 33938,
    902393, 347479, 75299, 540131, 250565, 293004, 702474, 509993, 225643, 566427, 139739, 759490,
    981957, 926245, 599782, 605201, 496631, 255801, 823733, 496948, 847721, 427833, 200659, 99907,
    102639, 691993, 452989, 372507, 445154, 432071, 490710, 906798, 765491, 57802, 707073, 686197,
    678568, 104198, 64556, 423179, 764587, 356784, 840482, 904529, 115576, 261735, 201896, 200448,
    563336, 471405, 147991, 443374, 193401, 293075, 486100, 262941, 917964, 969114, 80046, 465656,
    848272, 904189, 898546, 578057, 103664, 54045, 684823, 567847, 877638, 16474, 98793, 972366,
    791170, 890921, 248861, 175389, 427156, 510231, 505740, 225130, 907651, 421521, 947279, 62483,
    173634, 398382, 3260, 410386, 279085, 972524, 823157, 824267, 478110, 300105, 444555, 731429,
    766990, 822414, 583765, 695022, 754305, 511311, 163316, 200122, 312120, 229275, 62324, 608314,
    772476, 569532, 64918, 785309, 329838, 60942, 53578, 613554, 500948, 528276, 965047, 895141,
    557926, 166080, 60642, 533496, 85002, 893697, 195851, 72849, 624939, 72262, 709011, 904682,
    247629, 424389, 126710, 988335, 934533, 598347, 259175, 608040, 624398, 42672, 650468, 86965,
    440589, 690305, 613024, 593683, 549177, 332737, 981110, 274432, 215181, 703258, 751981, 330445,
    251280, 279517, 416011, 138235, 705318, 677856, 315569, 480434, 332535, 975146, 789387, 982188,
    77066, 10767, 481547, 652332, 591341, 105837, 77819, 564750, 224508, 531458, 279082, 139890,
    979593, 366962, 924653, 73132, 922981, 257150, 388477, 299830, 166409, 460469, 875244, 570605,
    738715, 318212, 642390, 847305, 686743, 555634, 9203, 701305, 857795, 582542, 314921, 978017,
    696613, 109618, 985539, 921782, 141814, 278312, 122035, 933931, 113235, 779480, 581097, 163998,
    286577, 296442, 635210, 221861, 753470,
];

#[tokio::test]
async fn stdev_rounds_to_nearest_even_past_the_staging_cliff() {
    let path = temp_path("m2-rne");
    let recorder = builtin_recorder(&path);
    for (index, value) in RNE_DISCRIMINATOR_DATASET.iter().enumerate() {
        let fingerprint = aiperf_mock_server::request::recorder::OslFingerprint {
            max_tokens: Some(*value),
            ..Default::default()
        };
        recorder.record_ids(
            1_700_000_000.0 + index as f64,
            "/v1/chat/completions",
            &format!("chatcmpl-{index}"),
            "m",
            &[24912],
            "chat_template",
            Some(false),
            &fingerprint,
        );
    }
    recorder.close();
    let summary: Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{path}.summary.json")).unwrap())
            .unwrap();
    let stdev = summary["per_endpoint"]["/v1/chat/completions"]["requested_osl"]["stdev"]
        .as_f64()
        .unwrap();
    // CPython statistics.stdev on this exact dataset (verified 2026-10-10).
    assert_eq!(stdev.to_bits(), 291_674.392_584_849_96_f64.to_bits());
    // …and unlike the n=900 pin, this dataset DOES discriminate: the
    // f64-midpoint (round-to-odd) form is exactly one ulp below.
    assert_ne!(stdev.to_bits(), 291_674.392_584_849_9_f64.to_bits());
}

#[tokio::test]
async fn responses_shares_one_request_id_between_record_and_response() {
    // L5: the oracle's make_ctx mints one id; the record and the served
    // response must carry the same `resp-` id.
    let path = temp_path("l5-resp-id");
    let recorder = builtin_recorder(&path);
    let (addr, _handle) = spawn_with_recorder(MockServerConfig::default(), recorder.clone()).await;
    let client = reqwest::Client::new();
    let resp = client
        .post(format!("http://{addr}/v1/responses"))
        .json(&json!({
            "model": "m",
            "input": "hello world",
            "max_output_tokens": 2
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();
    let response_id = body["id"].as_str().unwrap().to_string();
    drop(client);
    recorder.close();

    let record: Value = serde_json::from_str(
        std::fs::read_to_string(&path)
            .unwrap()
            .lines()
            .next()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(
        record["request_id"].as_str().unwrap(),
        response_id,
        "the record and the response share one id"
    );
    assert!(response_id.starts_with("resp-"));
}
