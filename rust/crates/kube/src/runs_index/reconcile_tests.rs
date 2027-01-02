// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Filesystem/SQLite controls for cache reconciliation and publication snapshots.

use super::*;
use serde_json::json;

fn ready_run(base: &Path, namespace: &str, epoch: &str, marker: Value) {
    let run = base.join(namespace).join("job").join(epoch);
    std::fs::create_dir_all(&run).expect("run directory");
    std::fs::write(
        run.join(READY_MARKER),
        serde_json::to_vec(&marker).expect("marker JSON"),
    )
    .expect("marker");
    std::fs::write(
        run.join(SUMMARY_JSON_NAME),
        b"{\"metrics\":{\"request_throughput\":{\"avg\":2}}}",
    )
    .expect("summary");
    std::fs::write(base.join(namespace).join("job/latest.txt"), epoch).expect("latest");
}

#[test]
fn rebuild_commits_latest_flags_and_sweep_rankings_inside_the_outer_transaction() {
    let base = tempfile::tempdir().expect("base");
    let index = RunsIndex::open(&base.path().join("index.sqlite")).expect("index");
    ready_run(
        base.path(),
        "ns",
        "1700000000",
        json!({"terminal_phase":"Succeeded"}),
    );
    let sweep = base.path().join("ns/sweeps/parent/1700000000");
    std::fs::create_dir_all(&sweep).expect("sweep");
    std::fs::write(
        sweep.join("aggregate.json"),
        serde_json::to_vec(&json!({
            "per_combination_metrics":[{"variation_idx":0,"variation_values":{"x":1},"metrics":{}}],
            "pareto_optimal":[{"variation_idx":0}],
            "best_configurations":{"best_throughput":{"parameters":{"x":1}}}
        }))
        .expect("aggregate JSON"),
    )
    .expect("aggregate");
    for force in [true, false] {
        let stats = index.bootstrap(base.path(), force).expect("atomic rebuild");
        assert_eq!((stats.runs_indexed, stats.sweep_variations_indexed), (1, 1));
        assert!(stats.catalog_complete);
        assert!(index.get_latest_run("ns", "job").expect("latest").is_some());
        let variations = index
            .list_sweep_variations("ns", "parent", "1700000000")
            .expect("variations");
        assert_eq!(variations[0].pareto_rank, Some(0));
        assert!(variations[0].is_best);
    }
}

#[test]
fn current_epoch_uses_both_pointer_and_live_incarnation_and_scopes_namespace() {
    let base = tempfile::tempdir().expect("base");
    let index = RunsIndex::open(&base.path().join(".aiperf_index.sqlite")).expect("index");
    for namespace in ["a", "b"] {
        ready_run(
            base.path(),
            namespace,
            "1700000000",
            json!({"terminal_phase":"Succeeded"}),
        );
    }
    index.bootstrap(base.path(), false).expect("bootstrap");
    assert!(
        index
            .get_current_run(base.path(), "a", "job", None)
            .expect("get")
            .is_some()
    );
    assert!(
        index
            .get_current_run(base.path(), "a", "job", Some("1700000001"))
            .expect("get")
            .is_none()
    );
    ready_run(
        base.path(),
        "a",
        "1700000001",
        json!({"terminal_phase":"Failed", "terminal_error":"failed"}),
    );
    assert!(
        index
            .get_current_run(base.path(), "a", "job", None)
            .expect("miss")
            .is_none()
    );
    assert!(
        index
            .index_run_from_disk(base.path(), "a", "job", "1700000001")
            .expect("backfill")
    );
    let row = index
        .get_current_run(base.path(), "a", "job", Some("1700000001"))
        .expect("get")
        .expect("current");
    assert_eq!(
        (row.epoch.as_str(), row.phase.as_str()),
        ("1700000001", "Failed")
    );
    assert_eq!(
        index
            .get_current_run(base.path(), "b", "job", None)
            .expect("get")
            .expect("other namespace")
            .epoch,
        "1700000000"
    );
    for invalid in ["../1700000000", "latest", "", "1700000000/child"] {
        std::fs::write(base.path().join("a/job/latest.txt"), invalid).expect("invalid pointer");
        assert_eq!(resolve_latest(base.path(), "a", "job"), None);
        assert!(!epoch_is_current(
            base.path(),
            "a",
            "job",
            "1700000001",
            None
        ));
    }
}

#[test]
fn rebuild_transaction_hides_partial_deletes_and_rolls_back_failure() {
    let base = tempfile::tempdir().expect("base");
    let path = base.path().join(".aiperf_index.sqlite");
    let index = RunsIndex::open(&path).expect("index");
    index
        .upsert_run_created("ns", "job", "1700000000", &json!({}))
        .expect("create");
    let reader = RunsIndex::open_readonly(&path).expect("reader");
    let result: Result<(), IndexError> = index.rebuild_transaction(|staging| {
        staging.delete_run("ns", "job", "1700000000")?;
        assert!(
            reader.get_run("ns", "job", "1700000000")?.is_some(),
            "another connection must see the old committed catalog"
        );
        Err(IndexError::Payload("injected traversal failure".to_owned()))
    });
    assert!(result.is_err());
    assert!(
        index
            .get_run("ns", "job", "1700000000")
            .expect("get")
            .is_some()
    );
    index
        .rebuild_transaction(|staging| staging.delete_run("ns", "job", "1700000000"))
        .expect("commit");
    assert!(
        reader
            .get_run("ns", "job", "1700000000")
            .expect("get")
            .is_none()
    );
}

#[test]
fn catalog_snapshot_rejects_completed_rebuild_and_incremental_update_races() {
    let base = tempfile::tempdir().expect("base");
    assert!(mark_catalog_complete(base.path()));
    let snapshot = catalog_snapshot(base.path()).expect("snapshot");
    assert!(snapshot.is_current(base.path()));
    let pending = begin_catalog_update(base.path(), "ns", "job", "1700000000");
    assert!(catalog_snapshot(base.path()).is_none());
    finish_catalog_update(pending.as_deref());
    assert!(catalog_is_complete(base.path()));
    assert!(
        !snapshot.is_current(base.path()),
        "a finished update must invalidate a pre-query snapshot too"
    );
    let snapshot = catalog_snapshot(base.path()).expect("new snapshot");
    mark_catalog_incomplete(base.path());
    assert!(mark_catalog_complete(base.path()));
    assert!(
        !snapshot.is_current(base.path()),
        "a full rebuild cannot reuse an earlier completeness proof"
    );
}

#[test]
fn new_or_quarantined_database_invalidates_old_completeness() {
    let base = tempfile::tempdir().expect("base");
    let path = base.path().join(".aiperf_index.sqlite");
    assert!(mark_catalog_complete(base.path()));
    let index = RunsIndex::open(&path).expect("fresh DB");
    assert!(!catalog_is_complete(base.path()));
    index.close();
    std::fs::write(&path, b"corrupt sqlite").expect("corrupt");
    assert!(mark_catalog_complete(base.path()));
    assert!(
        recover_corrupt_database(&path)
            .expect("quarantine")
            .is_some()
    );
    assert!(!catalog_is_complete(base.path()));
    assert!(mark_catalog_complete(base.path()));
    assert!(
        recover_corrupt_database(&path)
            .expect("absent DB")
            .is_none()
    );
    assert!(!catalog_is_complete(base.path()));
}

#[test]
fn terminal_markers_survive_a_cold_cache_and_cancellation_remains_monotonic() {
    for phase in ["Succeeded", "Failed", "Cancelled"] {
        let base = tempfile::tempdir().expect("base");
        let index = RunsIndex::open(&base.path().join(".aiperf_index.sqlite")).expect("index");
        ready_run(
            base.path(),
            "ns",
            "1700000000",
            json!({"terminal_phase":phase,"terminal_error":"failure"}),
        );
        assert!(
            index
                .index_run_from_disk(base.path(), "ns", "job", "1700000000")
                .expect("backfill")
        );
        let row = index
            .get_run("ns", "job", "1700000000")
            .expect("get")
            .expect("row");
        assert_eq!(row.phase, phase);
        assert_eq!(
            row.error.as_deref(),
            if phase == "Failed" {
                Some("failure")
            } else {
                None
            }
        );
        index
            .upsert_run_phase("ns", "job", "1700000000", "Cancelled")
            .expect("cancel");
        index
            .index_run_from_disk(base.path(), "ns", "job", "1700000000")
            .expect("reingest");
        let row = index
            .get_run("ns", "job", "1700000000")
            .expect("get")
            .expect("row");
        assert_eq!(row.phase, "Cancelled");
        assert_eq!(row.error, None);
    }
}

#[test]
fn schema_gate_is_nonmutating_and_v0_migration_is_atomic_and_idempotent() {
    let base = tempfile::tempdir().expect("base");
    let path = base.path().join("index.sqlite");
    let conn = Connection::open(&path).expect("connection");
    conn.execute_batch("CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT); INSERT INTO meta VALUES('schema_version','2');").expect("forward DB");
    let before = std::fs::read(&path).expect("before");
    assert!(matches!(
        RunsIndex::open(&path),
        Err(IndexError::SchemaTooNew { existing: 2, .. })
    ));
    assert_eq!(
        std::fs::read(&path).expect("after"),
        before,
        "even the journal mode must stay unchanged"
    );
    assert_eq!(
        conn.query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE name='runs'",
            [],
            |row| row.get::<_, i64>(0)
        )
        .expect("tables"),
        0
    );
    conn.execute("UPDATE meta SET value='0'", [])
        .expect("old version");
    drop(conn);
    for _ in 0..2 {
        let index = RunsIndex::open(&path).expect("idempotent migration");
        assert_eq!(
            index
                .get_meta(META_SCHEMA_VERSION)
                .expect("version")
                .as_deref(),
            Some("1")
        );
    }
    let conn = Connection::open(&path).expect("connection");
    conn.execute("UPDATE meta SET value=' 01 '", [])
        .expect("numeric spelling");
    drop(conn);
    assert!(RunsIndex::open_readonly(&path).is_ok());
    let absent = base.path().join("absent.sqlite");
    assert!(!integrity_check(&absent));
    assert!(!absent.exists(), "a health probe must never create a DB");
}

#[test]
fn failed_sidecar_cleanup_keeps_the_corrupt_database_in_place() {
    let base = tempfile::tempdir().expect("base");
    let path = base.path().join("index.sqlite");
    std::fs::write(&path, b"corrupt").expect("DB");
    std::fs::create_dir(base.path().join("index.sqlite-wal")).expect("blocked sidecar");
    assert!(recover_corrupt_database(&path).is_err());
    assert_eq!(
        std::fs::read(&path).expect("original DB remains"),
        b"corrupt"
    );
}

#[test]
fn unavailable_markers_and_epoch_listings_do_not_claim_empty_complete_success() {
    let base = tempfile::tempdir().expect("base");
    std::fs::create_dir(base.path().join(CATALOG_COMPLETE_MARKER)).expect("blocked proof");
    assert!(!mark_catalog_complete(base.path()));
    let index = RunsIndex::open(&base.path().join(".aiperf_index.sqlite"));
    assert!(
        index.is_err(),
        "failed proof invalidation must refuse DB initialization"
    );
    std::fs::remove_dir(base.path().join(CATALOG_COMPLETE_MARKER)).expect("clear obstruction");
    assert!(mark_catalog_complete(base.path()));
    std::fs::write(base.path().join(CATALOG_PENDING_DIR), b"not a directory")
        .expect("blocked pending");
    assert!(!catalog_is_complete(base.path()));
    assert!(try_list_run_epochs(&base.path().join("unmounted"), "ns", "job").is_err());
    assert!(
        try_list_run_epochs(base.path(), "ns", "job")
            .expect("available empty root")
            .is_empty()
    );
}

#[test]
fn actual_summary_and_variation_blobs_are_redacted_independently_of_metrics_envelopes() {
    let base = tempfile::tempdir().expect("base");
    let index = RunsIndex::open(&base.path().join("index.sqlite")).expect("index");
    let blob = zstd_compress_json(&json!({"input_config":{
        "dataset":{"path":"host/data?token=dataset-private"},
        "metadata":{"nested":[{"custom_secret":"metadata-private"}]}
    }}))
    .expect("unsafe source blob");
    index
        .upsert_run_completed(
            "ns",
            "job",
            "1700000000",
            &blob,
            &json!({}),
            &[],
            1,
            None,
            None,
            0,
            "Succeeded",
            None,
        )
        .expect("completion with independent metrics envelope");
    index
        .upsert_sweep_variation(
            "ns",
            "parent",
            "1700000000",
            0,
            &json!({}),
            "INDEPENDENT",
            None,
            &json!({}),
            None,
            &blob,
        )
        .expect("variation with independent metrics envelope");
    for table in ["runs", "sweep_variations"] {
        let stored: Vec<u8> = index
            .lock()
            .query_row(&format!("SELECT metrics_json FROM {table}"), [], |row| {
                row.get(0)
            })
            .expect("persisted blob");
        let text = String::from_utf8(zstd_decompress(&stored).expect("decode")).expect("text");
        for private in ["dataset-private", "metadata-private"] {
            assert!(!text.contains(private), "{table}: {text}");
        }
    }
    assert!(
        index
            .upsert_run_completed(
                "ns",
                "job",
                "1700000000",
                b"malformed-zstd",
                &json!({}),
                &[],
                1,
                None,
                None,
                0,
                "Failed",
                None
            )
            .is_err()
    );
    assert_eq!(
        index
            .get_run("ns", "job", "1700000000")
            .expect("get")
            .expect("row")
            .phase,
        "Succeeded"
    );
}

#[test]
fn old_summary_metadata_is_reredacted_and_malformed_cache_is_unavailable() {
    let base = tempfile::tempdir().expect("base");
    let index = RunsIndex::open(&base.path().join("index.sqlite")).expect("index");
    index
        .upsert_run_created("ns", "job", "1700000000", &json!({}))
        .expect("row");
    let unsafe_summary = json!({"input_config":{"datasets":[{"path":"host/data?token=dataset-private"}],
        "metadata":{"nested":[{"custom_secret":["metadata-private"]}]}}});
    index
        .lock()
        .execute(
            "UPDATE runs SET metrics_json=?1, endpoint=?2, error=?3",
            rusqlite::params![
                zstd_compress_json(&unsafe_summary).expect("blob"),
                "http://u:private@host/",
                "failed https://host/?token=error-private"
            ],
        )
        .expect("old row");
    let blob = index
        .get_summary_blob("ns", "job", "1700000000")
        .expect("read")
        .expect("blob");
    let text = String::from_utf8(zstd_decompress(&blob).expect("decoded")).expect("text");
    for secret in ["dataset-private", "metadata-private"] {
        assert!(!text.contains(secret), "{text}");
    }
    let row = index
        .get_run("ns", "job", "1700000000")
        .expect("read")
        .expect("row");
    assert!(!row.endpoint.expect("endpoint").contains("private"));
    assert!(!row.error.expect("error").contains("error-private"));
    index
        .lock()
        .execute("UPDATE runs SET metrics_json=x'1234'", [])
        .expect("corrupt blob");
    assert!(index.get_summary_blob("ns", "job", "1700000000").is_err());
}

#[test]
fn known_failure_metadata_and_cause_publish_in_one_statement() {
    let base = tempfile::tempdir().expect("base");
    let index = RunsIndex::open(&base.path().join("index.sqlite")).expect("index");
    index
        .upsert_run_phase("ns", "job", "1700000000", "Running")
        .expect("running");
    index
        .lock()
        .execute_batch(
            "CREATE TRIGGER require_inserted_failure_cause AFTER INSERT ON runs
        WHEN NEW.phase='Failed' AND (NEW.error IS NULL OR NEW.error='')
        BEGIN SELECT RAISE(ABORT, 'known failure must publish cause atomically'); END;
        CREATE TRIGGER require_updated_failure_cause AFTER UPDATE ON runs
        WHEN NEW.phase='Failed' AND (NEW.error IS NULL OR NEW.error='')
        BEGIN SELECT RAISE(ABORT, 'known failure must publish cause atomically'); END;",
        )
        .expect("publication guard");
    let metrics = json!({"metrics":{"request_throughput":{"avg":3.0,"unit":"req/s"}}});
    let blob = zstd_compress_json(&metrics).expect("blob");
    assert!(
        index
            .upsert_run_completed(
                "ns",
                "job",
                "1700000000",
                &blob,
                &metrics,
                &[],
                1,
                None,
                None,
                0,
                "Failed",
                None
            )
            .is_err(),
        "the split phase-first pattern is observable and invalid when the cause is known"
    );
    assert_eq!(
        index
            .get_run("ns", "job", "1700000000")
            .expect("get")
            .expect("row")
            .phase,
        "Running"
    );
    assert!(
        index
            .get_summary_blob("ns", "job", "1700000000")
            .expect("get")
            .is_none()
    );
    let reader = RunsIndex::open_readonly(index.path()).expect("independent reader");
    index
        .upsert_run_completed(
            "ns",
            "job",
            "1700000000",
            &blob,
            &metrics,
            &[],
            1,
            None,
            None,
            0,
            "Failed",
            Some("first material failure"),
        )
        .expect("paired terminal publication");
    let row = reader
        .get_run("ns", "job", "1700000000")
        .expect("read")
        .expect("published");
    assert_eq!(row.phase, "Failed");
    assert_eq!(row.error.as_deref(), Some("first material failure"));
    let narrow = reader
        .get_run_narrow_metrics("ns", "job", Some("1700000000"))
        .expect("read")
        .expect("metrics");
    assert_eq!(narrow["request_throughput_avg"], json!(3.0));
    index
        .upsert_run_failed("ns", "job", "1700000000", "later generic failure", "Failed")
        .expect("repeat");
    assert_eq!(
        reader
            .get_run("ns", "job", "1700000000")
            .expect("read")
            .expect("row")
            .error
            .as_deref(),
        Some("first material failure")
    );
}

#[test]
fn merge_projection_agrees_with_sql_for_phase_and_cause_precedence() {
    let base = tempfile::tempdir().expect("base");
    let index = RunsIndex::open(&base.path().join("index.sqlite")).expect("index");
    let blob = zstd_compress_json(&json!({})).expect("blob");
    let phases = [
        "Unknown",
        "Pending",
        "Running",
        "Succeeded",
        "PartiallyFailed",
        "Failed",
        "Cancelled",
    ];
    let mut counter = 0u64;
    for mode in ["phase", "completed", "failed"] {
        for existing in phases {
            for incoming in phases {
                for cause in [None, Some(""), Some("first indexed cause")] {
                    let epoch = (1_700_000_000 + counter).to_string();
                    counter += 1;
                    index
                        .upsert_run_phase("ns", "job", &epoch, existing)
                        .expect("seed");
                    index
                        .lock()
                        .execute(
                            "UPDATE runs SET error=?1 WHERE epoch=?2",
                            rusqlite::params![cause, epoch],
                        )
                        .expect("indexed cause");
                    let before = index
                        .get_run("ns", "job", &epoch)
                        .expect("get")
                        .expect("row");
                    let observed = TerminalRunState {
                        phase: incoming.to_owned(),
                        error: (mode != "phase").then(|| "observed cause".to_owned()),
                    };
                    let expected =
                        merge_run_state("ns", "job", &epoch, Some((&before).into()), &observed);
                    match mode {
                        "phase" => index.upsert_run_phase("ns", "job", &epoch, incoming),
                        "completed" => index.upsert_run_completed(
                            "ns",
                            "job",
                            &epoch,
                            &blob,
                            &json!({}),
                            &[],
                            1,
                            None,
                            None,
                            0,
                            incoming,
                            observed.error.as_deref(),
                        ),
                        _ => {
                            index.upsert_run_failed("ns", "job", &epoch, "observed cause", incoming)
                        }
                    }
                    .expect("write");
                    let actual = index
                        .get_run("ns", "job", &epoch)
                        .expect("get")
                        .expect("row");
                    assert_eq!(
                        (actual.phase, actual.error),
                        (expected.phase, expected.error),
                        "{mode}: {existing} + {incoming}, cause={cause:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn merge_projection_requires_exact_identity_and_prefers_nonempty_index_cause() {
    let base = tempfile::tempdir().expect("base");
    let index = RunsIndex::open(&base.path().join("index.sqlite")).expect("index");
    index
        .upsert_run_failed("ns", "job", "1700000000", "first indexed cause", "Failed")
        .expect("index");
    let mut indexed = index
        .get_run("ns", "job", "1700000000")
        .expect("get")
        .expect("row");
    let observed = TerminalRunState {
        phase: "Failed".to_owned(),
        error: Some("later generic disk cause".to_owned()),
    };
    assert_eq!(
        merge_run_state(
            "ns",
            "job",
            "1700000000",
            Some((&indexed).into()),
            &observed
        )
        .error
        .as_deref(),
        Some("first indexed cause")
    );
    indexed.error = Some(String::new());
    assert_eq!(
        merge_run_state(
            "ns",
            "job",
            "1700000000",
            Some((&indexed).into()),
            &observed
        )
        .error,
        observed.error
    );
    let unknown = TerminalRunState {
        phase: "Unknown".to_owned(),
        error: None,
    };
    for (namespace, job, epoch) in [
        ("other", "job", "1700000000"),
        ("ns", "other", "1700000000"),
        ("ns", "job", "1700000001"),
    ] {
        assert_eq!(
            merge_run_state(namespace, job, epoch, Some((&indexed).into()), &unknown),
            unknown
        );
    }
    indexed.phase = "Succeeded".to_owned();
    indexed.error = None;
    assert_eq!(
        merge_run_state("ns", "job", "1700000000", Some((&indexed).into()), &unknown).phase,
        "Succeeded"
    );
    let weaker = TerminalRunState {
        phase: "Unknown".to_owned(),
        error: Some("later diagnostic".to_owned()),
    };
    assert_eq!(
        merge_run_state("ns", "job", "1700000000", Some((&indexed).into()), &weaker).error,
        weaker.error
    );
    indexed.phase = "Cancelled".to_owned();
    indexed.error = Some("stale legacy failure".to_owned());
    assert_eq!(
        merge_run_state(
            "ns",
            "job",
            "1700000000",
            Some((&indexed).into()),
            &observed
        ),
        TerminalRunState {
            phase: "Cancelled".to_owned(),
            error: None
        }
    );
}

#[test]
fn merge_lattice_applies_to_every_direct_write_path() {
    let base = tempfile::tempdir().expect("base");
    let index = RunsIndex::open(&base.path().join("index.sqlite")).expect("index");
    let blob = zstd_compress_json(&json!({})).expect("blob");
    let phases = [
        ("Unknown", 0),
        ("Pending", 1),
        ("Running", 1),
        ("Succeeded", 2),
        ("PartiallyFailed", 3),
        ("Failed", 4),
        ("Cancelled", 5),
    ];
    let mut counter = 0u64;
    for mode in ["phase", "completed", "failed"] {
        for (existing, old_rank) in phases {
            for (incoming, new_rank) in phases {
                let epoch = (1_700_000_000 + counter).to_string();
                counter += 1;
                index
                    .upsert_run_phase("ns", "job", &epoch, existing)
                    .expect("seed");
                match mode {
                    "phase" => index.upsert_run_phase("ns", "job", &epoch, incoming),
                    "completed" => index.upsert_run_completed(
                        "ns",
                        "job",
                        &epoch,
                        &blob,
                        &json!({}),
                        &[],
                        1,
                        None,
                        None,
                        0,
                        incoming,
                        None,
                    ),
                    _ => index.upsert_run_failed("ns", "job", &epoch, "incoming cause", incoming),
                }
                .expect("incoming observation");
                let row = index
                    .get_run("ns", "job", &epoch)
                    .expect("get")
                    .expect("row");
                assert_eq!(
                    row.phase,
                    if new_rank >= old_rank {
                        incoming
                    } else {
                        existing
                    },
                    "{mode}: {existing} + {incoming}"
                );
            }
        }
    }
}

#[test]
fn merge_unknown_disk_evidence_cannot_erase_confirmed_success_during_force_rebuild() {
    let base = tempfile::tempdir().expect("base");
    let index = RunsIndex::open(&base.path().join("index.sqlite")).expect("index");
    ready_run(base.path(), "ns", "1700000000", json!({"ready":true}));
    index
        .upsert_run_completed(
            "ns",
            "job",
            "1700000000",
            &zstd_compress_json(&json!({})).expect("blob"),
            &json!({}),
            &[],
            1,
            None,
            None,
            0,
            "Succeeded",
            None,
        )
        .expect("confirmed completion");
    for force in [false, true] {
        index.bootstrap(base.path(), force).expect("rebuild");
        assert_eq!(
            index
                .get_current_run(base.path(), "ns", "job", None)
                .expect("get")
                .expect("current")
                .phase,
            "Succeeded"
        );
    }
    let sweep = base.path().join("ns/sweeps/parent/1700000000");
    std::fs::create_dir_all(&sweep).expect("sweep");
    std::fs::write(sweep.join("aggregate.json"), b"{}").expect("aggregate");
    std::fs::write(
        sweep.join("children.json"),
        serde_json::to_vec(&json!({"sweep_run_epoch":"1700000000", "children":[{
            "namespace":"ns", "name":"job", "child_run_epoch":"1700000000", "variation_index":0,
            "variation_label":"default", "variation_values":"{}", "trial_index":null
        }]}))
        .expect("JSON"),
    )
    .expect("children");
    index
        .index_sweep_from_disk(base.path(), "ns", "parent", "1700000000")
        .expect("parent reingest");
    assert_eq!(
        index
            .list_sweep_variations("ns", "parent", "1700000000")
            .expect("rows")[0]
            .phase
            .as_deref(),
        Some("Succeeded")
    );
}

#[test]
fn merge_repeated_blank_and_cancelled_causes_follow_one_rule() {
    let base = tempfile::tempdir().expect("base");
    let index = RunsIndex::open(&base.path().join("index.sqlite")).expect("index");
    let blob = zstd_compress_json(&json!({})).expect("blob");
    index
        .upsert_run_failed("ns", "job", "1700000000", "first indexed cause", "Failed")
        .expect("first");
    for incoming in ["", "replacement cause", ""] {
        index
            .upsert_run_completed(
                "ns",
                "job",
                "1700000000",
                &blob,
                &json!({}),
                &[],
                1,
                None,
                None,
                0,
                "Failed",
                Some(incoming),
            )
            .expect("completed");
        index
            .upsert_run_failed("ns", "job", "1700000000", incoming, "Failed")
            .expect("failed");
        assert_eq!(
            index
                .get_run("ns", "job", "1700000000")
                .expect("get")
                .expect("row")
                .error
                .as_deref(),
            Some("first indexed cause")
        );
    }
    index
        .upsert_run_failed("ns", "job", "1700000001", "", "Failed")
        .expect("blank observation");
    index
        .upsert_run_completed(
            "ns",
            "job",
            "1700000001",
            &blob,
            &json!({}),
            &[],
            1,
            None,
            None,
            0,
            "Failed",
            Some("first nonempty cause"),
        )
        .expect("fill blank");
    assert_eq!(
        index
            .get_run("ns", "job", "1700000001")
            .expect("get")
            .expect("row")
            .error
            .as_deref(),
        Some("first nonempty cause")
    );
    for epoch in ["1700000000", "1700000001"] {
        index
            .upsert_run_failed("ns", "job", epoch, "must be cleared", "Cancelled")
            .expect("cancel wins");
        index
            .upsert_run_completed(
                "ns",
                "job",
                epoch,
                &blob,
                &json!({}),
                &[],
                1,
                None,
                None,
                0,
                "Failed",
                Some("late failure"),
            )
            .expect("cannot undo cancel");
        let row = index
            .get_run("ns", "job", epoch)
            .expect("get")
            .expect("row");
        assert_eq!(row.phase, "Cancelled");
        assert_eq!(row.error, None);
    }
}

#[test]
fn merge_failure_keeps_first_nonempty_index_cause_across_phase_upgrade() {
    let base = tempfile::tempdir().expect("base");
    let index = RunsIndex::open(&base.path().join("index.sqlite")).expect("index");
    for (number, phase) in ["Unknown", "Running", "Succeeded"].into_iter().enumerate() {
        let epoch = (1_700_000_000 + number).to_string();
        index
            .upsert_run_failed("ns", "job", &epoch, "first indexed cause", phase)
            .expect("earlier observation");
        index
            .upsert_run_failed("ns", "job", &epoch, "later generic disk cause", "Failed")
            .expect("terminal observation");
        let row = index
            .get_run("ns", "job", &epoch)
            .expect("get")
            .expect("row");
        assert_eq!(row.phase, "Failed");
        assert_eq!(row.error.as_deref(), Some("first indexed cause"));
    }
}

#[test]
fn failed_row_is_not_promoted_by_an_out_of_order_success_marker() {
    let base = tempfile::tempdir().expect("base");
    let index = RunsIndex::open(&base.path().join("index.sqlite")).expect("index");
    ready_run(
        base.path(),
        "ns",
        "1700000000",
        json!({"terminal_phase":"Succeeded"}),
    );
    index
        .upsert_run_failed("ns", "job", "1700000000", "material worker loss", "Failed")
        .expect("failed");
    for force in [false, true] {
        index.bootstrap(base.path(), force).expect("backfill");
        for row in [
            index
                .get_run("ns", "job", "1700000000")
                .expect("get")
                .expect("row"),
            index
                .get_current_run(base.path(), "ns", "job", None)
                .expect("get")
                .expect("current"),
        ] {
            assert_eq!(row.phase, "Failed");
            assert_eq!(row.error.as_deref(), Some("material worker loss"));
        }
    }
    ready_run(
        base.path(),
        "ns",
        "1700000000",
        json!({"terminal_phase":"Failed"}),
    );
    let current = index
        .get_current_run(base.path(), "ns", "job", None)
        .expect("get")
        .expect("current");
    assert_eq!(current.error.as_deref(), Some("material worker loss"));
    index
        .bootstrap(base.path(), true)
        .expect("force with failed marker lacking error");
    assert_eq!(
        index
            .get_run("ns", "job", "1700000000")
            .expect("get")
            .expect("row")
            .error
            .as_deref(),
        Some("material worker loss")
    );
}

#[test]
fn delayed_phase_callbacks_clear_a_legacy_cancelled_error_without_changing_verdict() {
    let base = tempfile::tempdir().expect("base");
    let index = RunsIndex::open(&base.path().join("index.sqlite")).expect("index");
    index
        .upsert_run_phase("ns", "job", "1700000000", "Cancelled")
        .expect("cancelled");
    for phase in ["Pending", "Running", "Succeeded", "Failed"] {
        index
            .lock()
            .execute("UPDATE runs SET error='stale legacy failure'", [])
            .expect("legacy row");
        index
            .upsert_run_phase("ns", "job", "1700000000", phase)
            .expect("delayed callback");
        let row = index
            .get_run("ns", "job", "1700000000")
            .expect("get")
            .expect("row");
        assert_eq!(row.phase, "Cancelled");
        assert_eq!(row.error, None);
    }
}

#[test]
fn direct_writes_cannot_promote_failure_or_replace_its_first_cause() {
    let base = tempfile::tempdir().expect("base");
    let index = RunsIndex::open(&base.path().join("index.sqlite")).expect("index");
    let blob = zstd_compress_json(&json!({})).expect("blob");
    index
        .upsert_run_failed("ns", "job", "1700000000", "first failure", "Failed")
        .expect("failed");
    for phase in ["Pending", "Running", "Succeeded", "Unknown", "Failed"] {
        index
            .upsert_run_phase("ns", "job", "1700000000", phase)
            .expect("phase callback");
        index
            .upsert_run_completed(
                "ns",
                "job",
                "1700000000",
                &blob,
                &json!({}),
                &[],
                1,
                None,
                None,
                0,
                phase,
                None,
            )
            .expect("completion callback");
        index
            .upsert_run_failed("ns", "job", "1700000000", "replacement failure", phase)
            .expect("terminal callback");
        let row = index
            .get_run("ns", "job", "1700000000")
            .expect("get")
            .expect("row");
        assert_eq!(row.phase, "Failed");
        assert_eq!(row.error.as_deref(), Some("first failure"));
    }
    index
        .upsert_run_phase("ns", "job", "1700000001", "Failed")
        .expect("failure without cause");
    index
        .upsert_run_completed(
            "ns",
            "job",
            "1700000001",
            &blob,
            &json!({}),
            &[],
            1,
            None,
            None,
            0,
            "Failed",
            Some("first known cause"),
        )
        .expect("populate cause");
    assert_eq!(
        index
            .get_run("ns", "job", "1700000001")
            .expect("get")
            .expect("row")
            .error
            .as_deref(),
        Some("first known cause")
    );
    index
        .upsert_run_failed("ns", "job", "1700000000", "must be cleared", "Cancelled")
        .expect("cancel first");
    let row = index
        .get_run("ns", "job", "1700000000")
        .expect("get")
        .expect("row");
    assert_eq!(row.phase, "Cancelled");
    assert_eq!(row.error, None);
}

#[test]
fn partial_failure_is_not_upgraded_to_success_and_retains_its_first_cause() {
    let base = tempfile::tempdir().expect("base");
    let index = RunsIndex::open(&base.path().join("index.sqlite")).expect("index");
    let blob = zstd_compress_json(&json!({})).expect("blob");
    ready_run(
        base.path(),
        "ns",
        "1700000000",
        json!({"terminal_phase":"PartiallyFailed", "terminal_error":"first indexed failure"}),
    );
    index
        .bootstrap(base.path(), false)
        .expect("cold partial verdict");
    assert_eq!(
        index
            .get_run("ns", "job", "1700000000")
            .expect("get")
            .expect("row")
            .phase,
        "PartiallyFailed"
    );
    // Lifecycle evidence, unlike a marker-derived projection, survives a
    // later marker correction. Record the operator's partial outcome before
    // exercising the stale success callback.
    index
        .upsert_run_failed(
            "ns",
            "job",
            "1700000000",
            "first indexed failure",
            "PartiallyFailed",
        )
        .expect("operator partial verdict");
    index
        .upsert_run_completed(
            "ns",
            "job",
            "1700000000",
            &blob,
            &json!({}),
            &[],
            1,
            None,
            None,
            0,
            "Succeeded",
            None,
        )
        .expect("stale success callback");
    ready_run(
        base.path(),
        "ns",
        "1700000000",
        json!({"terminal_phase":"Succeeded"}),
    );
    for force in [false, true] {
        index
            .bootstrap(base.path(), force)
            .expect("partial evidence retained");
        assert_eq!(
            index
                .get_current_run(base.path(), "ns", "job", None)
                .expect("get")
                .expect("row")
                .phase,
            "PartiallyFailed"
        );
    }
    index
        .upsert_run_failed("ns", "job", "1700000000", "material failure", "Failed")
        .expect("stronger failure verdict");
    let row = index
        .get_run("ns", "job", "1700000000")
        .expect("get")
        .expect("row");
    assert_eq!(row.phase, "Failed");
    assert_eq!(row.error.as_deref(), Some("first indexed failure"));
}

#[test]
fn partial_failure_marker_can_be_corrected_without_operator_attestation() {
    let base = tempfile::tempdir().expect("base");
    let index = RunsIndex::open(&base.path().join("index.sqlite")).expect("index");
    ready_run(
        base.path(),
        "ns",
        "1700000000",
        json!({"terminal_phase":"PartiallyFailed", "terminal_error":"marker cause"}),
    );
    index.bootstrap(base.path(), false).expect("cold partial");
    index
        .upsert_run_completed(
            "ns",
            "job",
            "1700000000",
            &zstd_compress_json(&json!({})).expect("blob"),
            &json!({}),
            &[],
            1,
            None,
            None,
            0,
            "Succeeded",
            None,
        )
        .expect("weaker operator observation");
    let partial = index
        .indexed_phase("ns", "job", "1700000000")
        .expect("phase")
        .expect("row");
    assert_eq!(partial.phase, "PartiallyFailed");
    assert_eq!(partial.error.as_deref(), Some("marker cause"));
    assert_eq!(partial.source.as_deref(), Some(PHASE_SOURCE_READY_MARKER));

    for (marker, phase, source) in [
        (
            json!({"terminal_phase":"Succeeded"}),
            "Succeeded",
            PHASE_SOURCE_READY_MARKER,
        ),
        (json!({"ready":true}), "Unknown", PHASE_SOURCE_UNATTESTED),
    ] {
        ready_run(base.path(), "ns", "1700000000", marker);
        index.bootstrap(base.path(), true).expect("correct marker");
        let corrected = index
            .indexed_phase("ns", "job", "1700000000")
            .expect("phase")
            .expect("row");
        assert_eq!(corrected.phase, phase);
        assert_eq!(corrected.error, None);
        assert_eq!(corrected.source.as_deref(), Some(source));
    }
}

#[test]
fn variation_failure_survives_direct_and_forced_reingest_success() {
    let base = tempfile::tempdir().expect("base");
    let index = RunsIndex::open(&base.path().join("index.sqlite")).expect("index");
    let blob = zstd_compress_json(&json!({})).expect("blob");
    for phase in [Some("Failed"), Some("Succeeded"), None] {
        index
            .upsert_sweep_variation(
                "ns",
                "parent",
                "1700000000",
                0,
                &json!({}),
                "INDEPENDENT",
                phase,
                &json!({}),
                None,
                &blob,
            )
            .expect("upsert");
    }
    let sweep = base.path().join("ns/sweeps/parent/1700000000");
    std::fs::create_dir_all(&sweep).expect("sweep");
    std::fs::write(sweep.join("aggregate.json"), serde_json::to_vec(&json!({"per_combination_metrics":[{"variation_idx":0,"phase":"Succeeded","metrics":{}}]})).expect("JSON")).expect("aggregate");
    index.bootstrap(base.path(), true).expect("force");
    assert_eq!(
        index
            .list_sweep_variations("ns", "parent", "1700000000")
            .expect("rows")[0]
            .phase
            .as_deref(),
        Some("Failed")
    );
}

#[test]
fn cold_mixed_variation_verdicts_match_the_warm_upsert_precedence() {
    // Each group holds two trials whose adverse verdicts disagree, in both
    // authored orders; the cold rebuild must index what warm upserts keep.
    let groups: [(i64, [&str; 2]); 3] = [
        (0, ["Failed", "Cancelled"]),
        (1, ["Cancelled", "Failed"]),
        (2, ["PartiallyFailed", "Failed"]),
    ];
    let blob = zstd_compress_json(&json!({})).expect("blob");

    let warm_base = tempfile::tempdir().expect("warm base");
    let warm = RunsIndex::open(&warm_base.path().join("index.sqlite")).expect("warm index");
    for (idx, phases) in groups {
        for phase in phases {
            warm.upsert_sweep_variation(
                "ns",
                "parent",
                "1700000000",
                idx,
                &json!({}),
                "INDEPENDENT",
                Some(phase),
                &json!({}),
                None,
                &blob,
            )
            .expect("warm upsert");
        }
    }

    let cold_base = tempfile::tempdir().expect("cold base");
    let cold = RunsIndex::open(&cold_base.path().join("index.sqlite")).expect("cold index");
    let rows = groups
        .iter()
        .flat_map(|(idx, phases)| {
            phases.iter().enumerate().map(move |(trial, phase)| {
                json!({"variation_idx": idx, "trial_index": trial, "phase": phase, "metrics": {}})
            })
        })
        .collect::<Vec<_>>();
    let sweep = cold_base.path().join("ns/sweeps/parent/1700000000");
    std::fs::create_dir_all(&sweep).expect("sweep");
    std::fs::write(
        sweep.join("aggregate.json"),
        serde_json::to_vec(&json!({"per_combination_metrics": rows})).expect("JSON"),
    )
    .expect("aggregate");
    cold.bootstrap(cold_base.path(), false)
        .expect("cold bootstrap");

    let phases = |index: &RunsIndex| {
        index
            .list_sweep_variations("ns", "parent", "1700000000")
            .expect("rows")
            .into_iter()
            .map(|row| row.phase)
            .collect::<Vec<_>>()
    };
    let expected = ["Cancelled", "Cancelled", "Failed"]
        .map(|phase| Some(phase.to_owned()))
        .to_vec();
    assert_eq!(phases(&warm), expected);
    assert_eq!(phases(&cold), expected);
}

#[cfg(unix)]
#[test]
fn parent_refresh_failure_does_not_skip_the_separate_failure_cause_stamp() {
    use std::os::unix::fs::symlink;
    let base = tempfile::tempdir().expect("base");
    let external = tempfile::tempdir().expect("external");
    let index = RunsIndex::open(&base.path().join("index.sqlite")).expect("index");
    std::fs::create_dir(base.path().join("ns")).expect("namespace");
    symlink(external.path(), base.path().join("ns/sweeps")).expect("refused sweep directory");
    assert!(mark_catalog_complete(base.path()));
    index
        .upsert_run_completed(
            "ns",
            "job",
            "1700000000",
            &zstd_compress_json(&json!({})).expect("blob"),
            &json!({}),
            &[],
            1,
            None,
            None,
            0,
            "Failed",
            None,
        )
        .expect("primary terminal row survives auxiliary failure");
    index
        .upsert_run_failed(
            "ns",
            "job",
            "1700000000",
            "original material failure",
            "Failed",
        )
        .expect("separate cause stamp still reached");
    let row = index
        .get_run("ns", "job", "1700000000")
        .expect("get")
        .expect("row");
    assert_eq!(row.phase, "Failed");
    assert_eq!(row.error.as_deref(), Some("original material failure"));
    assert!(!catalog_is_complete(base.path()));
}

#[cfg(unix)]
#[test]
fn linked_markers_summaries_pointers_and_databases_do_not_admit_external_state() {
    use std::os::unix::fs::symlink;
    let base = tempfile::tempdir().expect("base");
    let external = tempfile::tempdir().expect("external");
    let index = RunsIndex::open(&base.path().join("index.sqlite")).expect("index");
    let run = base.path().join("ns/job/1700000000");
    ready_run(
        base.path(),
        "ns",
        "1700000000",
        json!({"terminal_phase":"Succeeded"}),
    );
    index.bootstrap(base.path(), false).expect("bootstrap");
    std::fs::rename(run.join(READY_MARKER), external.path().join("marker"))
        .expect("external marker");
    symlink(external.path().join("marker"), run.join(READY_MARKER)).expect("marker link");
    assert!(!is_run_ready(&run));
    assert!(
        index
            .get_current_run(base.path(), "ns", "job", None)
            .expect("get")
            .is_none()
    );
    std::fs::remove_file(run.join(READY_MARKER)).expect("unlink");
    std::fs::rename(external.path().join("marker"), run.join(READY_MARKER))
        .expect("restore marker");
    std::fs::rename(run.join(SUMMARY_JSON_NAME), external.path().join("summary"))
        .expect("external summary");
    symlink(external.path().join("summary"), run.join(SUMMARY_JSON_NAME)).expect("summary link");
    assert!(
        !index
            .index_run_from_disk(base.path(), "ns", "job", "1700000000")
            .expect("refused summary")
    );
    std::fs::rename(
        base.path().join("ns/job/latest.txt"),
        external.path().join("pointer"),
    )
    .expect("external pointer");
    symlink(
        external.path().join("pointer"),
        base.path().join("ns/job/latest.txt"),
    )
    .expect("pointer link");
    assert_eq!(resolve_latest(base.path(), "ns", "job"), None);
    let linked_db = base.path().join("linked.sqlite");
    symlink(index.path(), &linked_db).expect("DB link");
    assert!(RunsIndex::open(&linked_db).is_err());
    assert!(RunsIndex::open_readonly(&linked_db).is_err());
    assert!(!integrity_check(&linked_db));
}

#[test]
fn partial_older_table_is_not_falsely_restamped_as_v1() {
    let base = tempfile::tempdir().expect("base");
    let path = base.path().join("index.sqlite");
    let conn = Connection::open(&path).expect("connection");
    conn.execute_batch(SCHEMA_V1).expect("V1 layout");
    conn.execute("INSERT INTO meta VALUES('schema_version','0')", [])
        .expect("old version");
    conn.execute("ALTER TABLE runs DROP COLUMN gpu_name", [])
        .expect("incomplete old table");
    assert!(RunsIndex::open(&path).is_err());
    assert_eq!(
        conn.query_row(
            "SELECT value FROM meta WHERE key='schema_version'",
            [],
            |row| row.get::<_, String>(0)
        )
        .expect("not restamped"),
        "0"
    );
}

#[test]
fn terminal_child_completion_and_backfill_refresh_an_unindexed_parent_variation() {
    let base = tempfile::tempdir().expect("base");
    let index = RunsIndex::open(&base.path().join(".aiperf_index.sqlite")).expect("index");
    let sweep = base.path().join("ns/sweeps/parent/1700000000");
    std::fs::create_dir_all(&sweep).expect("sweep");
    std::fs::write(sweep.join("aggregate.json"), b"{}").expect("aggregate");
    std::fs::write(
        sweep.join("children.json"),
        serde_json::to_vec(&json!({"sweep_run_epoch":"1700000000", "children":[{
            "namespace":"ns", "name":"job", "child_run_epoch":"1700000000", "variation_index":0,
            "variation_label":"default", "variation_values":"{}", "trial_index":null
        }]}))
        .expect("JSON"),
    )
    .expect("children");
    assert_eq!(
        index
            .index_sweep_from_disk(base.path(), "ns", "parent", "1700000000")
            .expect("no child yet"),
        0
    );
    ready_run(
        base.path(),
        "ns",
        "1700000000",
        json!({"terminal_phase":"Failed"}),
    );
    let metrics = json!({"metrics":{"request_throughput":{"avg":2}}});
    index
        .upsert_run_completed(
            "ns",
            "job",
            "1700000000",
            &zstd_compress_json(&metrics).expect("blob"),
            &metrics,
            &[],
            1,
            None,
            None,
            0,
            "Failed",
            None,
        )
        .expect("completion callback");
    for pass in 0..2 {
        if pass == 1 {
            index
                .delete_sweep_epoch("ns", "parent", "1700000000")
                .expect("lost variation cache");
            index
                .index_run_from_disk(base.path(), "ns", "job", "1700000000")
                .expect("lazy reingest");
        }
        let variations = index
            .list_sweep_variations("ns", "parent", "1700000000")
            .expect("variations");
        assert_eq!(variations.len(), 1, "publication pass {pass}");
        assert_eq!(variations[0].phase.as_deref(), Some("Failed"));
    }
}
