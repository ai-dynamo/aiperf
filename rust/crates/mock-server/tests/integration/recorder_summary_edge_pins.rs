// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Edge-case pins for the recorder's shutdown summary and request-id handling:
//! - summary `stdev` matches CPython when the f64 seed is NOT a
//!   neighbor of the true root (the walk must tighten to the adjacent
//!   bracket before the exact midpoint compare).
//! - prompt text containing a literal special token is RECORDED (the
//!   oracle's real `_TiktokenAdapter.encode` path uses
//!   `allowed_special="all"` — it does not raise).
//! - `/v1/messages` and `/v1/ranking` share one request id between
//!   the record and the served response (as `/v1/responses` does).
//! - the shutdown summary's top-token selection scales with unique
//!   token ids (no per-comparison linear scans).

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_mock_server::MockServerConfig;
use aiperf_mock_server::request::recorder::RequestRecorder;
use serde_json::{Value, json};

fn temp_path(name: &str) -> String {
    let dir = std::env::temp_dir().join(format!("aiperf-gate4-test-{}-{name}", std::process::id()));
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

fn builtin_recorder(path: &str) -> Arc<RequestRecorder> {
    let tokenizer: Arc<dyn TextTokenizer> = Arc::new(TiktokenTokenizer::builtin());
    Arc::new(RequestRecorder::open(path, tokenizer, false).unwrap())
}

/// The end-to-end discriminator (a product-traffic
/// witness: 770 `max_tokens` values whose
/// stdev's f64 seed lands 1 ulp above the root's ceil, leaving a
/// non-adjacent bracket). CPython `statistics.stdev` = 505318.1408699951
/// (bits 0x411ed79890403958); the un-tightened walk returns ...959.
const BRACKET_DISCRIMINATOR_DATASET: [u64; 770] = [
    255255, 1439350, 1504063, 776450, 1724733, 1177592, 848350, 1072487, 1393491, 1575865, 482495,
    1298897, 929999, 400052, 1418348, 503652, 268911, 675252, 1258989, 852593, 679417, 1131746,
    650963, 798535, 1475353, 1387793, 587140, 214649, 1466332, 1204336, 798293, 153902, 1600036,
    886765, 1123532, 922639, 591679, 708270, 846938, 954085, 541172, 283146, 1644803, 439867,
    1092159, 413769, 1078494, 641065, 22842, 571179, 1302196, 1392871, 829447, 1567654, 305075,
    68437, 813026, 1361160, 1090682, 21730, 167667, 1216220, 343947, 396058, 1713294, 19627,
    488954, 1742602, 628323, 666280, 539474, 1644992, 1292858, 1142376, 1722827, 1473228, 70410,
    1737225, 1495525, 739585, 563538, 1038550, 351696, 738968, 498326, 1068497, 779892, 718070,
    1220231, 1544946, 703776, 1667598, 1044541, 1192597, 1274326, 419160, 154220, 256180, 52966,
    1581011, 1041196, 376413, 883122, 200361, 413405, 1459239, 114978, 335856, 1556002, 616094,
    1469515, 841259, 189958, 154746, 784209, 1156116, 736948, 1665746, 1508702, 929908, 959811,
    988844, 1357372, 701587, 1535654, 13901, 384262, 815201, 485749, 382168, 215113, 942681,
    1347459, 1546065, 7873, 1648630, 119856, 1288553, 468957, 842369, 1259758, 26513, 1228986,
    86639, 389778, 612458, 974242, 719039, 1209071, 1691116, 1093070, 194456, 336123, 300054,
    1236709, 989394, 1069544, 374551, 327042, 405515, 1147713, 758728, 668609, 1622402, 1537062,
    863604, 1119322, 673940, 875786, 430657, 576402, 1183298, 684678, 740925, 928194, 1024876,
    1667559, 7679, 132071, 811993, 1348746, 1671337, 386590, 29923, 1167619, 1076268, 937141,
    819125, 264151, 547060, 402386, 271440, 265753, 1200661, 1560701, 1010223, 832786, 1372379,
    1424750, 190580, 126179, 1218845, 1232135, 1349875, 1107151, 1687660, 1717156, 958922, 1663883,
    450062, 735366, 1571119, 1126118, 349417, 1197995, 833593, 818100, 1727743, 487774, 1057377,
    347935, 1183113, 1534724, 116456, 835512, 364693, 1141431, 182825, 1518310, 1708743, 611720,
    494562, 1049620, 601845, 1238972, 509662, 726245, 967223, 1189345, 332757, 1655733, 890353,
    742225, 99962, 1551723, 17644, 1495733, 1560079, 471583, 1198904, 1661161, 676061, 1430608,
    340337, 1390330, 1499381, 923013, 719651, 643248, 705578, 624875, 1066034, 156997, 1440163,
    1399958, 1353288, 85314, 1449874, 843857, 1553015, 410638, 33910, 755086, 791909, 232976,
    195899, 410204, 303558, 1281639, 1657456, 29107, 746515, 1217222, 59831, 1362659, 472358,
    1425047, 827523, 533011, 866524, 475528, 73012, 1085844, 951367, 992953, 1422211, 349196,
    710400, 1028594, 869015, 1407210, 589930, 261840, 280072, 1278721, 1574666, 155720, 550729,
    1620257, 715791, 782001, 1446452, 1372499, 20383, 728329, 354824, 1055526, 41047, 518590,
    314861, 1235689, 1617752, 794753, 380164, 1725696, 1592306, 961172, 1746915, 405817, 1251699,
    1243189, 1738512, 604550, 772091, 1164182, 1294799, 795433, 1592837, 1048030, 931847, 1642848,
    628998, 644479, 147639, 1264017, 1262312, 1558825, 1706355, 112358, 1414771, 1102516, 243097,
    396656, 802196, 97768, 950185, 1051932, 188638, 690883, 340301, 1639328, 4635, 658178, 689154,
    1312537, 1565137, 352972, 457450, 1476906, 1136765, 1128703, 1298994, 1162540, 50541, 252343,
    1373568, 1409520, 1522771, 684206, 844256, 1033556, 1687026, 114549, 1497932, 615444, 1059606,
    427201, 966113, 748609, 493665, 1107497, 547138, 1223130, 1624951, 1704230, 1081163, 1231152,
    1704083, 787979, 120404, 850987, 169572, 190038, 1043008, 572934, 335591, 736738, 1506762,
    939594, 1517573, 1675753, 1144794, 147465, 1108257, 477234, 1156272, 60862, 961378, 130401,
    989718, 340475, 305517, 186257, 1031892, 307936, 381891, 676934, 438912, 1438221, 1429920,
    1224475, 1686977, 1670310, 1743109, 1224566, 1099453, 649063, 256130, 1735790, 1172977, 895335,
    339008, 705986, 786376, 428037, 1589046, 1138392, 124708, 126721, 340080, 481123, 509267,
    1514653, 1332587, 1581362, 1019640, 1094822, 652139, 954103, 244670, 1061212, 1215429, 1248073,
    516875, 781405, 199980, 905833, 1720164, 408133, 655732, 1736968, 200338, 300407, 244130,
    986165, 905350, 376798, 1456548, 932847, 1730753, 836450, 1458962, 221812, 973803, 139126,
    1601034, 1384762, 1541859, 1673772, 282301, 1668313, 988593, 950960, 1159742, 1361371, 760325,
    678448, 119671, 1227415, 703826, 817, 29366, 601666, 1125303, 792112, 611711, 239063, 518089,
    1168026, 187365, 228298, 1395376, 1527883, 610596, 1749053, 1552889, 1302213, 1230454, 203014,
    1644884, 1659601, 213187, 1532659, 1092605, 1121597, 701264, 912129, 949099, 188670, 1513934,
    13197, 128843, 465923, 397298, 1470758, 836379, 474080, 678003, 782876, 1211945, 1164595,
    1238560, 1300259, 725895, 152760, 998004, 1378426, 98061, 79782, 1600379, 620768, 1051940,
    51110, 648115, 965610, 799400, 1301779, 267996, 1301579, 1579358, 569180, 1200457, 1625635,
    776494, 625088, 1119587, 1462139, 1560555, 863587, 514502, 143076, 1416379, 776791, 581904,
    1176145, 764674, 1035475, 1661699, 1357809, 1573576, 748899, 262350, 949616, 379339, 203410,
    175268, 515526, 533357, 58997, 1155149, 939616, 193009, 1687721, 1475316, 799754, 436993,
    1007862, 92505, 1736425, 13809, 663542, 1517540, 1749015, 904474, 879688, 1488212, 20498,
    1423587, 1686060, 693583, 219446, 627503, 1290324, 675298, 1158105, 837876, 436619, 1706096,
    518096, 995325, 210742, 378254, 316659, 1018122, 940099, 147154, 1435325, 946236, 916037,
    1116473, 1634995, 603007, 181228, 948994, 669285, 353095, 459562, 799372, 334134, 1655634,
    662296, 1455216, 1677379, 806406, 327417, 1604540, 870055, 374813, 1308860, 346219, 1578760,
    1695681, 1212877, 796403, 73554, 1011943, 938522, 699071, 1157680, 1608429, 1455284, 314418,
    1729781, 542981, 1048468, 291615, 253058, 888851, 259680, 1264330, 326326, 748183, 926981,
    1671787, 831628, 331725, 259944, 270309, 1504540, 527670, 766641, 139450, 836294, 911666,
    642851, 375236, 1589734, 1163537, 793060, 102140, 303108, 699870, 715218, 1048070, 794456,
    1628813, 783481, 807889, 522713, 800602, 236002, 1192601, 1163593, 965215, 796505, 272109,
    1347664, 464398, 1335831, 1710213, 660156, 465020, 1719205, 511966, 1185589, 1699938, 46054,
    684399, 155451, 1523060, 590116, 318541, 127663, 350604, 727908, 1628097, 1003085, 1295552,
    239001, 923000, 9127, 273055, 519169, 156387, 1512917, 259075, 1619729, 989846, 1642040,
    286023, 1734052, 666237, 1215736, 197075, 1335723, 756478, 999250, 727777, 237078, 1259142,
    1348456, 409971, 1081016, 331972, 860564, 489294, 1562617, 1071327, 1692683, 1700261, 124392,
    360251, 501661, 1176861, 1221492, 1568079, 1040900, 1476511, 194990, 1206409,
];

#[tokio::test]
async fn stdev_tightens_the_bracket_when_the_seed_is_not_a_neighbor() {
    let path = temp_path("b1-bracket");
    let recorder = builtin_recorder(&path);
    for (index, value) in BRACKET_DISCRIMINATOR_DATASET.iter().enumerate() {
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
    // CPython statistics.stdev on this exact dataset (verified 2026-10-10,
    // matching the product-traffic witness: oracle ...9951).
    assert_eq!(stdev.to_bits(), 505_318.140_869_995_1_f64.to_bits());
    // The non-adjacent-bracket form is exactly one ulp high.
    assert_ne!(stdev.to_bits(), 505_318.140_869_995_2_f64.to_bits());
}

#[tokio::test]
async fn literal_special_token_rows_are_recorded() {
    // The oracle's REAL adapter path (`_TiktokenAdapter.encode`
    // with `allowed_special="all"`) RECORDS rows whose prompt contains a
    // literal special token (ids 199999/200018 appear in the summary's
    // top tokens). The premise was a raw-tiktoken seam probe —
    // false on the product path.
    let path = temp_path("b2-special");
    let recorder = builtin_recorder(&path);
    let special = ["<", "|endoftext", "|", ">"].concat();
    let (addr, _handle) = spawn_with_recorder(MockServerConfig::default(), recorder.clone()).await;
    let client = reqwest::Client::new();
    let resp = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "m",
            "messages": [{"role": "user", "content": format!("hello {special} world")}],
            "max_tokens": 2
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200, "the request serves normally");
    drop(client);
    recorder.close();

    let rows: Vec<Value> = std::fs::read_to_string(&path)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(
        rows.len(),
        1,
        "the row IS recorded (oracle real-path behavior): {rows:?}"
    );
    let summary: Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{path}.summary.json")).unwrap())
            .unwrap();
    let top = summary["per_endpoint"]["/v1/chat/completions"]["vocab_distribution"]["top_tokens"]
        .as_array()
        .unwrap();
    assert!(
        top.iter().any(|entry| entry["id"] == json!(199_999_u64)),
        "id 199999 (the literal special token) appears in top tokens: {top:?}"
    );
}

#[tokio::test]
async fn messages_shares_one_request_id_between_record_and_response() {
    // The oracle's make_ctx mints ONE `msg_mock_…` id for the
    // record and the response. The native recorded the build-minted
    // `msg-…` id but served `msg_…` (a second mint).
    let path = temp_path("m3b-messages");
    let recorder = builtin_recorder(&path);
    let (addr, _handle) = spawn_with_recorder(MockServerConfig::default(), recorder.clone()).await;
    let client = reqwest::Client::new();
    let resp = client
        .post(format!("http://{addr}/v1/messages"))
        .header("anthropic-version", "2023-06-01")
        .json(&json!({
            "model": "m",
            "max_tokens": 2,
            "messages": [{"role": "user", "content": "hi"}]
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
}

#[tokio::test]
async fn ranking_shares_one_request_id_between_record_and_response() {
    // The ranking routes recorded `rank-…` from one mint and
    // served a second `rank-…` from another.
    let path = temp_path("m3b-ranking");
    let recorder = builtin_recorder(&path);
    let (addr, _handle) = spawn_with_recorder(MockServerConfig::default(), recorder.clone()).await;
    let client = reqwest::Client::new();
    let resp = client
        .post(format!("http://{addr}/v1/ranking"))
        .json(&json!({
            "model": "m",
            "query": {"text": "q"},
            "passages": [{"text": "a"}, {"text": "b"}]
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
}

#[tokio::test]
async fn shutdown_summary_top_tokens_scale_with_unique_ids() {
    // The top-10 selection must not scan the first-seen list
    // per comparison (the oracle's Counter.most_common is a heap pass).
    // 100k unique ids shut down in milliseconds with the stable sort, versus
    // 43,059 ms for a per-comparison scan. The assert budget is generous —
    // the per-comparison scan CANNOT meet it, the sort
    // clears it with orders of magnitude to spare.
    let path = temp_path("m1-scale");
    let recorder = builtin_recorder(&path);
    {
        // Drive the summary builder directly with 100k unique ids via one
        // prompt id array per batch (id arrays are a supported contract).
        let mut stats_ids: Vec<u64> = (0..100_000_u64).collect();
        // A few hot ids so the top-10 content is deterministic.
        stats_ids.extend([24912, 24912, 24912, 2375, 2375]);
        let fingerprint = aiperf_mock_server::request::recorder::OslFingerprint::default();
        // Split across many rows to keep any single request realistic.
        for (row, chunk) in stats_ids.chunks(1000).enumerate() {
            recorder.record_ids(
                1_700_000_000.0 + row as f64,
                "/v1/completions",
                &format!("cmpl-{row}"),
                "m",
                &chunk
                    .iter()
                    .map(|v| u32::try_from(*v).unwrap())
                    .collect::<Vec<u32>>(),
                "prompt_token_ids",
                Some(false),
                &fingerprint,
            );
        }
    }
    let start = std::time::Instant::now();
    recorder.close();
    let elapsed = start.elapsed();
    assert!(
        elapsed < Duration::from_secs(10),
        "shutdown summary took {elapsed:?} — the per-comparison position() scan is back"
    );
    let summary: Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{path}.summary.json")).unwrap())
            .unwrap();
    let top = summary["per_endpoint"]["/v1/completions"]["vocab_distribution"]["top_tokens"]
        .as_array()
        .unwrap();
    assert_eq!(top[0]["id"], json!(24_912_u64));
    assert_eq!(top[0]["count"], json!(4_u64));
    assert_eq!(top[1]["id"], json!(2_375_u64));
    // Ties keep first-seen order: ids 0..99997 in encounter order after the
    // two hot ids.
    assert_eq!(top[2]["id"], json!(0_u64));
    assert_eq!(top[3]["id"], json!(1_u64));
}
