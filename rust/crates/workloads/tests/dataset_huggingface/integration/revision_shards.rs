// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Revision-pinned shard download and read window integration coverage.

mod download_window {
    //! Revision-pinned shard acquisition: resolved order, first-error precedence,
    //! prefetch overlap, and the download budget of a row-capped run.

    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use aiperf_workloads::dataset::DatasetFetcher;
    use aiperf_workloads::dataset::error::{DatasetError, Result};
    use aiperf_workloads::dataset::huggingface::load_public_rows;
    use aiperf_workloads::dataset::loader::{DatasetSource, LoadConfig};
    use async_trait::async_trait;
    use bytes::Bytes;

    const DATASET: &str = "acme/widgets";
    const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

    /// One shard the fake Hub serves.
    struct Shard {
        path: String,
        body: Bytes,
        fail: bool,
    }

    /// A Hub stub that records every shard download and, when `concurrency` is
    /// greater than one, holds a download until a peer arrives — which is how the
    /// overlap test distinguishes a prefetch window from the serial loop.
    struct CountingHub {
        shards: Vec<Shard>,
        metadata: Bytes,
        downloads: std::sync::Mutex<Vec<String>>,
        in_flight: AtomicUsize,
        peak: AtomicUsize,
        barrier: tokio::sync::Barrier,
        overlap_pair: bool,
    }

    impl CountingHub {
        fn new(shards: Vec<Shard>, concurrency: usize) -> Self {
            let siblings: Vec<serde_json::Value> = shards
                .iter()
                .map(|shard| {
                    serde_json::json!({
                        "rfilename": shard.path,
                        "size": shard.body.len(),
                    })
                })
                .collect();
            let metadata = Bytes::from(
                serde_json::json!({"sha": COMMIT, "siblings": siblings})
                    .to_string()
                    .into_bytes(),
            );
            Self {
                shards,
                metadata,
                downloads: std::sync::Mutex::new(Vec::new()),
                in_flight: AtomicUsize::new(0),
                peak: AtomicUsize::new(0),
                barrier: tokio::sync::Barrier::new(2),
                overlap_pair: concurrency > 1,
            }
        }

        fn downloads(&self) -> Vec<String> {
            self.downloads.lock().unwrap().clone()
        }

        fn peak(&self) -> usize {
            self.peak.load(Ordering::SeqCst)
        }

        fn shard(&self, path: &str) -> Option<&Shard> {
            self.shards.iter().find(|shard| shard.path == path)
        }
    }

    #[async_trait]
    impl DatasetFetcher for CountingHub {
        async fn fetch(
            &self,
            url: &str,
            _cache_key: &str,
            _bearer_token: Option<&str>,
        ) -> Result<Bytes> {
            if url.contains("/api/datasets/") {
                return Ok(self.metadata.clone());
            }
            let marker = format!("/resolve/{COMMIT}/");
            let path = url
                .split_once(&marker)
                .map(|(_, tail)| tail)
                .ok_or_else(|| DatasetError::Validation(format!("unexpected URL {url}")))?;
            let shard = self
                .shard(path)
                .ok_or_else(|| DatasetError::Validation(format!("unknown shard {path}")))?;
            self.downloads.lock().unwrap().push(path.to_owned());
            let in_flight = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            self.peak.fetch_max(in_flight, Ordering::SeqCst);
            // Only the first pair rendezvous; an odd tail never waits for a peer.
            // The watchdog fails closed on a serial regression instead of allowing
            // a late-scheduled peer to turn a correct overlap into peak == 1.
            if self.overlap_pair && self.shards.iter().take(2).any(|shard| shard.path == path) {
                tokio::time::timeout(std::time::Duration::from_secs(10), self.barrier.wait())
                    .await
                    .expect("the first two shard downloads must rendezvous");
            }
            self.in_flight.fetch_sub(1, Ordering::SeqCst);
            if shard.fail {
                return Err(DatasetError::Validation(format!("shard {path} failed")));
            }
            Ok(shard.body.clone())
        }

        async fn fetch_uncached(
            &self,
            url: &str,
            bearer_token: Option<&str>,
            _max_response_body_bytes: Option<u64>,
        ) -> Result<Bytes> {
            self.fetch(url, "", bearer_token).await
        }
    }

    /// `count` shards of `rows_per_shard` rows each, named so the resolved order is
    /// the index order.
    fn shards(count: usize, rows_per_shard: usize) -> Vec<Shard> {
        (0..count)
            .map(|index| {
                let mut body = String::new();
                for row in 0..rows_per_shard {
                    body.push_str(&format!("{{\"shard\":{index},\"row\":{row}}}\n"));
                }
                Shard {
                    path: format!("data/train-{index:05}-of-{count:05}.jsonl"),
                    body: Bytes::from(body),
                    fail: false,
                }
            })
            .collect()
    }

    fn config<F>(max_rows: Option<usize>, hub: Arc<F>) -> LoadConfig
    where
        F: DatasetFetcher + 'static,
    {
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: DATASET.to_owned(),
            config: "default".to_owned(),
            split: "train".to_owned(),
            max_rows,
            revision: Some(COMMIT.to_owned()),
        });
        config.fetcher = hub;
        config.bearer_token = None;
        config
    }

    fn coordinates(rows: &[aiperf_workloads::dataset::loader::RawRow]) -> Vec<(i64, i64)> {
        rows.iter()
            .map(|row| {
                (
                    row.value["shard"].as_i64().unwrap(),
                    row.value["row"].as_i64().unwrap(),
                )
            })
            .collect()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn uncapped_reads_every_shard_in_resolved_order() {
        let hub = Arc::new(CountingHub::new(shards(3, 2), 2));
        let rows = load_public_rows(&config(None, Arc::clone(&hub)))
            .await
            .unwrap();
        assert_eq!(
            coordinates(&rows),
            vec![(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)],
            "rows must follow the sorted shard order"
        );
        assert_eq!(hub.downloads().len(), 3);
        assert!(
            hub.peak() >= 2,
            "an uncapped run must overlap shard downloads, peak was {}",
            hub.peak()
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn capped_run_does_not_fetch_shards_it_never_reads() {
        let hub = Arc::new(CountingHub::new(shards(5, 1), 1));
        let rows = load_public_rows(&config(Some(2), Arc::clone(&hub)))
            .await
            .unwrap();
        assert_eq!(coordinates(&rows), vec![(0, 0), (1, 0)]);
        let downloads = hub.downloads();
        assert_eq!(
            downloads,
            vec![
                "data/train-00000-of-00005.jsonl".to_owned(),
                "data/train-00001-of-00005.jsonl".to_owned(),
            ],
            "a capped run must download exactly the shards it reads"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn capped_body_run_retains_only_the_requested_prefix() {
        // The Body route validates the whole document before truncating; bounded
        // decoding itself is proved by revision_streaming's malformed-tail case.
        let hub = Arc::new(CountingHub::new(shards(3, 4), 1));
        let rows = load_public_rows(&config(Some(2), Arc::clone(&hub)))
            .await
            .unwrap();
        assert_eq!(coordinates(&rows), vec![(0, 0), (0, 1)]);
        assert_eq!(hub.downloads().len(), 1, "only the first shard is needed");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn first_failing_shard_in_source_order_wins() {
        let mut shards = shards(4, 1);
        shards[1].fail = true;
        shards[2].fail = true;
        let hub = Arc::new(CountingHub::new(shards, 2));
        let error = load_public_rows(&config(None, hub)).await.unwrap_err();
        assert!(
            error.to_string().contains("train-00001"),
            "the earliest failing shard must be reported, got {error}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn single_shard_capped_and_uncapped() {
        let hub = Arc::new(CountingHub::new(shards(1, 3), 1));
        let rows = load_public_rows(&config(Some(1), Arc::clone(&hub)))
            .await
            .unwrap();
        assert_eq!(coordinates(&rows), vec![(0, 0)]);
        assert_eq!(hub.downloads().len(), 1);
        assert_eq!(hub.peak(), 1, "a single shard has nothing to overlap");

        let hub = Arc::new(CountingHub::new(shards(1, 3), 1));
        let rows = load_public_rows(&config(None, hub)).await.unwrap();
        assert_eq!(coordinates(&rows), vec![(0, 0), (0, 1), (0, 2)]);
    }

    /// The default read window an uncapped multi-shard load keeps in flight.
    /// Mirrors the private `DEFAULT_HF_SHARD_READ_CONCURRENCY` in the crate; the test only
    /// needs the count.
    ///
    /// It must track that constant: it is private, so this integration test cannot
    /// derive it, and a change there without a matching change here would make the
    /// window assertions below fail loudly. The suite leaves the
    /// `AIPERF_DATASET_HF_SHARD_READ_CONCURRENCY` selector unset.
    const PREFETCH_WINDOW: usize = 8;

    /// A Hub stub whose first shard fails once the whole prefetch window is in
    /// flight, and whose remaining shards park until released — recording how many
    /// ever ran to completion.
    ///
    /// The parked downloads are what distinguishes cancellation from detachment:
    /// dropping a `JoinHandle` leaves a detached task running, so releasing it
    /// after the load fails would let it finish and record a completion.
    struct FailingFirstShardHub {
        shards: Vec<Shard>,
        metadata: Bytes,
        started: std::sync::Mutex<Vec<String>>,
        completed: AtomicUsize,
        started_count: tokio::sync::watch::Sender<usize>,
        dropped: tokio::sync::mpsc::UnboundedSender<()>,
        drop_events: std::sync::Mutex<Option<tokio::sync::mpsc::UnboundedReceiver<()>>>,
        release: tokio::sync::watch::Sender<bool>,
    }

    impl FailingFirstShardHub {
        fn new(shards: Vec<Shard>) -> Self {
            let siblings: Vec<serde_json::Value> = shards
                .iter()
                .map(|shard| {
                    serde_json::json!({
                        "rfilename": shard.path,
                        "size": shard.body.len(),
                    })
                })
                .collect();
            let metadata = Bytes::from(
                serde_json::json!({"sha": COMMIT, "siblings": siblings})
                    .to_string()
                    .into_bytes(),
            );
            let (dropped, drop_events) = tokio::sync::mpsc::unbounded_channel();
            Self {
                shards,
                metadata,
                started: std::sync::Mutex::new(Vec::new()),
                completed: AtomicUsize::new(0),
                started_count: tokio::sync::watch::channel(0).0,
                dropped,
                drop_events: std::sync::Mutex::new(Some(drop_events)),
                release: tokio::sync::watch::channel(false).0,
            }
        }

        fn started(&self) -> Vec<String> {
            self.started.lock().unwrap().clone()
        }

        fn completed(&self) -> usize {
            self.completed.load(Ordering::SeqCst)
        }

        /// Let every parked download resume. An aborted task is gone and never sees
        /// this; a detached one wakes and records a completion.
        ///
        /// `send_replace` updates the stored value even when no receiver exists yet,
        /// so a detached task that subscribes after this call still observes the
        /// release instead of parking forever — which would make the test pass
        /// against a leaking implementation.
        fn release(&self) {
            self.release.send_replace(true);
        }
    }

    /// Sent only when the parked fetch future has actually been destroyed.
    struct DownloadDropped(tokio::sync::mpsc::UnboundedSender<()>);

    impl Drop for DownloadDropped {
        fn drop(&mut self) {
            let _ = self.0.send(());
        }
    }

    #[async_trait]
    impl DatasetFetcher for FailingFirstShardHub {
        async fn fetch(
            &self,
            url: &str,
            _cache_key: &str,
            _bearer_token: Option<&str>,
        ) -> Result<Bytes> {
            if url.contains("/api/datasets/") {
                return Ok(self.metadata.clone());
            }
            let marker = format!("/resolve/{COMMIT}/");
            let path = url
                .split_once(&marker)
                .map(|(_, tail)| tail)
                .ok_or_else(|| DatasetError::Validation(format!("unexpected URL {url}")))?;
            let shard = self
                .shards
                .iter()
                .find(|shard| shard.path == path)
                .ok_or_else(|| DatasetError::Validation(format!("unknown shard {path}")))?;
            // Construct the drop witness before publishing arrival: once the
            // window fills, every parked future has a destruction receipt.
            let _drop =
                (shard.path != self.shards[0].path).then(|| DownloadDropped(self.dropped.clone()));
            {
                let mut started = self.started.lock().unwrap();
                started.push(path.to_owned());
                self.started_count.send_replace(started.len());
            }
            if shard.path == self.shards[0].path {
                let mut started = self.started_count.subscribe();
                tokio::time::timeout(
                    std::time::Duration::from_secs(10),
                    started.wait_for(|count| *count >= PREFETCH_WINDOW),
                )
                .await
                .expect("the prefetch window must fill")
                .expect("arrival sender remains live");
                return Err(DatasetError::Validation(format!("shard {path} failed")));
            }
            // Park until the test releases the downloads, then record that this
            // one actually ran to completion.
            let mut released = self.release.subscribe();
            let _ = released.wait_for(|released| *released).await;
            self.completed.fetch_add(1, Ordering::SeqCst);
            Ok(shard.body.clone())
        }

        async fn fetch_uncached(
            &self,
            url: &str,
            bearer_token: Option<&str>,
            _max_response_body_bytes: Option<u64>,
        ) -> Result<Bytes> {
            self.fetch(url, "", bearer_token).await
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn failed_shard_aborts_the_other_prefetched_downloads() {
        // Ten shards so the failure happens while eight are in flight and two more
        // are still unstarted: a leaked read would keep downloading and could
        // start the tail too.
        let hub = Arc::new(FailingFirstShardHub::new(shards(10, 1)));
        let error = load_public_rows(&config(None, Arc::clone(&hub)))
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("train-00000"),
            "the failing shard must be reported, got {error}"
        );
        let started = hub.started();
        assert_eq!(
            started.len(),
            PREFETCH_WINDOW,
            "the load must start exactly one prefetch window, got {started:?}"
        );
        // Concurrent tasks record their start in scheduling order, so compare the
        // set rather than the arrival order.
        let mut sorted = started.clone();
        sorted.sort();
        let expected: Vec<String> = (0..PREFETCH_WINDOW)
            .map(|index| format!("data/train-{index:05}-of-00010.jsonl"))
            .collect();
        assert_eq!(
            sorted, expected,
            "the failed load must not start any shard beyond the window"
        );

        // Destruction receipts, not a quiet-time sample, distinguish abort from
        // detach. A detached task stays parked and cannot send its Drop receipt.
        let mut drops = hub.drop_events.lock().unwrap().take().unwrap();
        for _ in 1..PREFETCH_WINDOW {
            tokio::time::timeout(std::time::Duration::from_secs(10), drops.recv())
                .await
                .expect("queued download must be destroyed, not detached")
                .expect("drop witness sender remains live");
        }
        hub.release();
        assert_eq!(
            hub.completed(),
            0,
            "a prefetched download must not run to completion after the load failed"
        );
        assert_eq!(
            hub.started().len(),
            PREFETCH_WINDOW,
            "no download may start after the load has failed"
        );
    }

    /// Shard 2 fails before shard 0 resolves; shard 1 parks so any incorrect
    /// refill after consuming shard 0 has an opportunity to start.
    struct OutOfOrderFailureHub {
        inner: CountingHub,
        failed: tokio::sync::watch::Sender<bool>,
        release: tokio::sync::watch::Sender<bool>,
    }

    #[async_trait]
    impl DatasetFetcher for OutOfOrderFailureHub {
        async fn fetch(&self, url: &str, key: &str, token: Option<&str>) -> Result<Bytes> {
            let result = self.inner.fetch(url, key, token).await;
            if url.contains("/resolve/") {
                if url.contains("train-00002") {
                    self.failed.send_replace(true);
                } else if url.contains("train-00000") {
                    let mut failed = self.failed.subscribe();
                    failed.wait_for(|failed| *failed).await.unwrap();
                } else if url.contains("train-00001") {
                    let mut release = self.release.subscribe();
                    release.wait_for(|release| *release).await.unwrap();
                }
            }
            result
        }

        async fn fetch_uncached(
            &self,
            url: &str,
            token: Option<&str>,
            _max_response_body_bytes: Option<u64>,
        ) -> Result<Bytes> {
            self.fetch(url, "", token).await
        }
    }

    #[tokio::test]
    async fn out_of_order_failure_stops_window_refills() {
        // Ten shards: the first read window holds shards 0 through 7, so shard 8
        // is the first refill a known failure must prevent.
        let mut input = shards(10, 1);
        input[2].fail = true;
        let hub = Arc::new(OutOfOrderFailureHub {
            inner: CountingHub::new(input, 1),
            failed: tokio::sync::watch::channel(false).0,
            release: tokio::sync::watch::channel(false).0,
        });
        let config = config(None, Arc::clone(&hub));
        let load = load_public_rows(&config);
        tokio::pin!(load);
        assert!(futures::poll!(&mut load).is_pending());
        let mut failed = hub.failed.subscribe();
        tokio::time::timeout(
            std::time::Duration::from_secs(10),
            failed.wait_for(|failed| *failed),
        )
        .await
        .unwrap()
        .unwrap();
        // On this current-thread runtime shard 2 has returned its error before
        // we can resume. Poll through shard 0 into the deliberately parked shard 1.
        assert!(futures::poll!(&mut load).is_pending());
        tokio::task::yield_now().await;
        assert!(
            hub.inner
                .downloads()
                .iter()
                .all(|path| !path.contains("train-00008")),
            "a known out-of-order failure must prevent the next window refill"
        );
        hub.release.send_replace(true);
        let error = load.await.unwrap_err();
        assert!(error.to_string().contains("train-00002"), "{error}");
    }

    /// A Hub stub whose shard 2 panics, whose shard 0 waits for that panic, and
    /// whose shard 1 parks until released.
    struct OutOfOrderPanicHub {
        inner: CountingHub,
        panicked: tokio::sync::watch::Sender<bool>,
        release: tokio::sync::watch::Sender<bool>,
    }

    #[async_trait]
    impl DatasetFetcher for OutOfOrderPanicHub {
        async fn fetch(&self, url: &str, key: &str, token: Option<&str>) -> Result<Bytes> {
            if url.contains("/resolve/") {
                if url.contains("train-00002") {
                    let _ = self.inner.fetch(url, key, token).await;
                    self.panicked.send_replace(true);
                    panic!("synthetic out-of-order panic");
                } else if url.contains("train-00000") {
                    let mut panicked = self.panicked.subscribe();
                    panicked.wait_for(|panicked| *panicked).await.unwrap();
                } else if url.contains("train-00001") {
                    let mut release = self.release.subscribe();
                    release.wait_for(|release| *release).await.unwrap();
                }
            }
            self.inner.fetch(url, key, token).await
        }

        async fn fetch_uncached(
            &self,
            url: &str,
            token: Option<&str>,
            max_response_body_bytes: Option<u64>,
        ) -> Result<Bytes> {
            self.inner
                .fetch_uncached(url, token, max_response_body_bytes)
                .await
        }
    }

    /// A panic is a known failure too: it must stop refills before ordered
    /// consumption reaches the panicked shard, and surface without its payload.
    #[tokio::test]
    async fn out_of_order_panic_stops_window_refills() {
        let hub = Arc::new(OutOfOrderPanicHub {
            inner: CountingHub::new(shards(10, 1), 1),
            panicked: tokio::sync::watch::channel(false).0,
            release: tokio::sync::watch::channel(false).0,
        });
        let config = config(None, Arc::clone(&hub));
        let load = load_public_rows(&config);
        tokio::pin!(load);
        assert!(futures::poll!(&mut load).is_pending());
        let mut panicked = hub.panicked.subscribe();
        tokio::time::timeout(
            std::time::Duration::from_secs(10),
            panicked.wait_for(|panicked| *panicked),
        )
        .await
        .unwrap()
        .unwrap();
        // On this current-thread runtime shard 2 has panicked before we can
        // resume. Poll through shard 0 into the deliberately parked shard 1.
        assert!(futures::poll!(&mut load).is_pending());
        tokio::task::yield_now().await;
        assert!(
            hub.inner
                .downloads()
                .iter()
                .all(|path| !path.contains("train-00008")),
            "a known out-of-order panic must prevent the next window refill"
        );
        hub.release.send_replace(true);
        let error = load.await.unwrap_err();
        assert!(matches!(&error, DatasetError::TaskFailed { .. }), "{error}");
        assert!(error.to_string().contains("train-00002"), "{error}");
        assert!(
            !error.to_string().contains("synthetic out-of-order panic"),
            "{error}"
        );
    }

    /// A Hub stub that holds the read window's second shard plan until shard 0's
    /// failure has been published, so a stop check before each initial spawn is
    /// observable on a multi-thread runtime.
    ///
    /// After revision resolution, each `allows_hf_hub_streaming` call builds the
    /// next window plan in shard order. Shard 0's fetch spawns a sentinel before
    /// failing; on a one-worker runtime the sentinel runs only after shard 0's
    /// task has finished, by which point its failure is published.
    struct FillRaceHub {
        inner: CountingHub,
        resolved: std::sync::atomic::AtomicBool,
        plans: AtomicUsize,
        published: Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>,
    }

    #[async_trait]
    impl DatasetFetcher for FillRaceHub {
        async fn fetch(&self, url: &str, key: &str, token: Option<&str>) -> Result<Bytes> {
            if url.contains("/api/datasets/") {
                self.resolved.store(true, Ordering::SeqCst);
            }
            let result = self.inner.fetch(url, key, token).await;
            if url.contains("/resolve/") && url.contains("train-00000") {
                let published = Arc::clone(&self.published);
                tokio::spawn(async move {
                    let (lock, changed) = &*published;
                    *lock.lock().unwrap() = true;
                    changed.notify_all();
                });
                return Err(DatasetError::Validation(
                    "shard data/train-00000-of-00010.jsonl failed".to_owned(),
                ));
            }
            result
        }

        async fn fetch_uncached(
            &self,
            url: &str,
            token: Option<&str>,
            max_response_body_bytes: Option<u64>,
        ) -> Result<Bytes> {
            self.inner
                .fetch_uncached(url, token, max_response_body_bytes)
                .await
        }

        fn allows_hf_hub_streaming(&self) -> bool {
            if self.resolved.load(Ordering::SeqCst)
                && self.plans.fetch_add(1, Ordering::SeqCst) == 1
            {
                let (lock, changed) = &*self.published;
                let (_published, wait) = changed
                    .wait_timeout_while(
                        lock.lock().unwrap(),
                        std::time::Duration::from_secs(10),
                        |published| !*published,
                    )
                    .unwrap();
                assert!(!wait.timed_out(), "shard 0's failure must be published");
            }
            false
        }
    }

    /// A failure published while the initial window is still filling must stop
    /// the fill: at most shards 0 and 1 are ever planned, never the rest of the
    /// eight-shard window. Without a stop check in the fill, all eight shards
    /// are planned.
    #[tokio::test(flavor = "multi_thread", worker_threads = 1)]
    async fn failure_during_initial_fill_stops_the_fill() {
        let hub = Arc::new(FillRaceHub {
            inner: CountingHub::new(shards(10, 1), 1),
            resolved: std::sync::atomic::AtomicBool::new(false),
            plans: AtomicUsize::new(0),
            published: Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new())),
        });
        let error = load_public_rows(&config(None, Arc::clone(&hub)))
            .await
            .unwrap_err();
        assert!(error.to_string().contains("train-00000"), "{error}");
        let plans = hub.plans.load(Ordering::SeqCst);
        assert!(
            (1..=2).contains(&plans),
            "the fill must stop once shard 0's failure is published, planned {plans}"
        );
        let downloads = hub.inner.downloads();
        assert!(
            downloads
                .iter()
                .all(|path| path.contains("train-00000") || path.contains("train-00001")),
            "no shard past the stop may start: {downloads:?}"
        );
    }

    struct PanickingHub(CountingHub);

    #[async_trait]
    impl DatasetFetcher for PanickingHub {
        async fn fetch(&self, url: &str, key: &str, token: Option<&str>) -> Result<Bytes> {
            if url.contains("/resolve/") {
                panic!("synthetic fetcher defect");
            }
            self.0.fetch(url, key, token).await
        }

        async fn fetch_uncached(
            &self,
            url: &str,
            token: Option<&str>,
            _max_response_body_bytes: Option<u64>,
        ) -> Result<Bytes> {
            self.fetch(url, "", token).await
        }
    }

    #[tokio::test]
    async fn download_task_panic_is_not_a_corpus_validation_failure() {
        let hub = Arc::new(PanickingHub(CountingHub::new(shards(2, 1), 1)));
        let error = load_public_rows(&config(None, hub)).await.unwrap_err();
        // Shards are consumed in order, so the first shard's panic is reported,
        // named by its coordinate and never by its payload.
        assert!(matches!(&error, DatasetError::TaskFailed { .. }), "{error}");
        let message = error.to_string();
        assert!(
            message.contains(&format!(
                "hf://{DATASET}@{COMMIT}/data/train-00000-of-00002.jsonl"
            )),
            "{message}"
        );
        assert!(message.contains("task panicked"), "{message}");
        assert!(!message.contains("synthetic fetcher defect"), "{message}");
    }
}

mod read_window {
    //! Revision fan-out through the real offline hf-hub cache and blocking readers.

    use std::sync::{Arc, Condvar, Mutex};
    use std::time::Duration;

    use aiperf_workloads::dataset::loader::{
        AcquisitionPolicy, DatasetSource, LoadConfig, RawRow, RowOrigin, TypedRowDecoder,
    };
    use aiperf_workloads::dataset::{DatasetError, DatasetFetcher};
    use bytes::Bytes;

    const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

    struct MetadataOnlyFetcher(Bytes);

    #[async_trait::async_trait]
    impl DatasetFetcher for MetadataOnlyFetcher {
        async fn fetch(
            &self,
            url: &str,
            _cache_key: &str,
            _bearer_token: Option<&str>,
        ) -> aiperf_workloads::dataset::Result<Bytes> {
            assert!(url.contains("/api/datasets/"), "whole-body fallback: {url}");
            Ok(self.0.clone())
        }

        async fn fetch_uncached(
            &self,
            url: &str,
            bearer_token: Option<&str>,
            _max_response_body_bytes: Option<u64>,
        ) -> aiperf_workloads::dataset::Result<Bytes> {
            self.fetch(url, url, bearer_token).await
        }

        fn allows_hf_hub_streaming(&self) -> bool {
            true
        }
    }

    fn source(
        home: &std::path::Path,
        shards: &[(String, Vec<u8>)],
        cap: Option<usize>,
    ) -> LoadConfig {
        let siblings = shards
            .iter()
            .map(|(path, body)| {
                crate::dataset_huggingface_integration::hf_cache::warm_branch_cache(
                    home, "org/ds", COMMIT, COMMIT, path, body,
                );
                serde_json::json!({"rfilename": path, "size": body.len()})
            })
            .collect::<Vec<_>>();
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/ds".into(),
            config: "default".into(),
            split: "train".into(),
            max_rows: cap,
            revision: Some(COMMIT.into()),
        });
        config.fetcher = Arc::new(MetadataOnlyFetcher(Bytes::from(
            serde_json::json!({"sha": COMMIT, "siblings": siblings}).to_string(),
        )));
        // The warmed layout is the public Hub's, so pin that authority at
        // construction; ambient `HF_ENDPOINT` must not select another root.
        config.acquisition = AcquisitionPolicy::Network {
            hf_endpoint: "https://huggingface.co".to_owned(),
            remote_cache_dir: None,
            ambient_netrc: true,
        };
        config
    }

    fn jsonl_shards(count: usize) -> Vec<(String, Vec<u8>)> {
        (0..count)
            .map(|index| {
                (
                    format!("data/train-{index:05}-of-{count:05}.jsonl"),
                    format!("{{\"id\":{}}}\n{{\"id\":{}}}\n", index * 2, index * 2 + 1)
                        .into_bytes(),
                )
            })
            .collect()
    }

    fn assert_same_rows(serial: &[RawRow], parallel: &[RawRow]) {
        assert_eq!(serial.len(), parallel.len());
        for (index, (serial, parallel)) in serial.iter().zip(parallel).enumerate() {
            assert_eq!(serial.value, parallel.value);
            assert_eq!(serial.wire, parallel.wire);
            assert_eq!(serial.origin, parallel.origin);
            match &parallel.origin {
                RowOrigin::JsonPointer { pointer, .. } => {
                    assert!(pointer.contains(&format!("train-{:05}-", index / 2)));
                    assert!(pointer.ends_with(&format!("#/{}", index % 2)));
                }
                other => panic!("streaming origin required, got {other:?}"),
            }
        }
    }

    #[test]
    fn streaming_jsonl_fanout_preserves_rows_wire_origins_and_raw_decode_policy() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::streaming_jsonl_fanout_preserves_rows_wire_origins_and_raw_decode_policy"
            ),
            &[],
        ) {
            return;
        }
        let home = tempfile::tempdir().unwrap();
        let serial = source(home.path(), &jsonl_shards(3), Some(6));
        let parallel = source(home.path(), &jsonl_shards(3), None);
        crate::dataset_huggingface_integration::hf_cache::with_hf_env(
            &[
                ("HF_HOME", home.path().to_str().unwrap()),
                ("HF_HUB_OFFLINE", "1"),
            ],
            || {
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .unwrap();
                let serial_rows = runtime
                    .block_on(aiperf_workloads::dataset::huggingface::load_raw_rows(
                        &serial,
                    ))
                    .unwrap();
                let parallel_rows = runtime
                    .block_on(aiperf_workloads::dataset::huggingface::load_raw_rows(
                        &parallel,
                    ))
                    .unwrap();
                assert_same_rows(&serial_rows, &parallel_rows);
                assert_eq!(parallel_rows.len(), 6);
                for (id, row) in parallel_rows.iter().enumerate() {
                    assert_eq!(row.value["id"], id);
                    assert!(row.wire.is_some());
                }
                let documents = runtime
                    .block_on(aiperf_workloads::dataset::huggingface::load_raw_documents(
                        &parallel,
                    ))
                    .unwrap();
                assert_eq!(documents.len(), parallel_rows.len());
                for (document, built) in documents.iter().zip(&parallel_rows) {
                    assert_eq!(Some(&document.wire), built.wire.as_ref());
                    assert_eq!(document.origin, built.origin);
                }
                // The public raw-document route leaves JSONL syntax to its
                // consumer. Hardcoding Build in the fan-out would reject this.
                let deferred_shards = (0..2)
                    .map(|index| {
                        (
                            format!("deferred/train-{index:05}-of-00002.jsonl"),
                            b"{not-json}\n".to_vec(),
                        )
                    })
                    .collect::<Vec<_>>();
                let deferred = source(home.path(), &deferred_shards, None);
                let documents = runtime
                    .block_on(aiperf_workloads::dataset::huggingface::load_raw_documents(
                        &deferred,
                    ))
                    .unwrap();
                assert_eq!(documents.len(), 2);
                assert!(
                    documents
                        .iter()
                        .all(|row| row.wire.as_ref() == b"{not-json}")
                );
                assert!(
                    runtime
                        .block_on(aiperf_workloads::dataset::huggingface::load_raw_rows(
                            &deferred
                        ))
                        .is_err()
                );
                let capped = source(home.path(), &jsonl_shards(3), Some(3));
                let decoded = Arc::new(Mutex::new(Vec::new()));
                let observed = decoded.clone();
                let decoder: TypedRowDecoder = Arc::new(move |index, bytes| {
                    let value: serde_json::Value = serde_json::from_slice(bytes).unwrap();
                    observed
                        .lock()
                        .unwrap()
                        .push((index, value["id"].as_u64().unwrap()));
                    None
                });
                let rows = runtime
                    .block_on(
                        aiperf_workloads::dataset::huggingface::load_public_rows_capped_typed(
                            &capped, decoder,
                        ),
                    )
                    .unwrap();
                assert_eq!(rows.len(), 3);
                assert_eq!(*decoded.lock().unwrap(), [(0, 0), (1, 1), (0, 2)]);
            },
        );
    }

    fn parquet_shards() -> Vec<(String, Vec<u8>)> {
        use parquet::data_type::Int64Type;
        use parquet::file::writer::SerializedFileWriter;
        use parquet::schema::parser::parse_message_type;

        (0..3)
            .map(|index| {
                let schema =
                    Arc::new(parse_message_type("message schema { REQUIRED INT64 id; }").unwrap());
                let mut bytes = Vec::new();
                {
                    let mut writer =
                        SerializedFileWriter::new(&mut bytes, schema, Default::default()).unwrap();
                    let mut group = writer.next_row_group().unwrap();
                    let mut column = group.next_column().unwrap().unwrap();
                    column
                        .typed::<Int64Type>()
                        .write_batch(&[index * 2, index * 2 + 1], None, None)
                        .unwrap();
                    column.close().unwrap();
                    group.close().unwrap();
                    writer.close().unwrap();
                }
                (format!("data/train-{index:05}-of-00003.parquet"), bytes)
            })
            .collect()
    }

    #[test]
    fn streaming_parquet_fanout_matches_the_serial_reader() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::streaming_parquet_fanout_matches_the_serial_reader"
            ),
            &[],
        ) {
            return;
        }
        let home = tempfile::tempdir().unwrap();
        let serial = source(home.path(), &parquet_shards(), Some(6));
        let parallel = source(home.path(), &parquet_shards(), None);
        crate::dataset_huggingface_integration::hf_cache::with_hf_env(
            &[
                ("HF_HOME", home.path().to_str().unwrap()),
                ("HF_HUB_OFFLINE", "1"),
            ],
            || {
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .unwrap();
                let serial = runtime
                    .block_on(aiperf_workloads::dataset::huggingface::load_raw_rows(
                        &serial,
                    ))
                    .unwrap();
                let parallel = runtime
                    .block_on(aiperf_workloads::dataset::huggingface::load_raw_rows(
                        &parallel,
                    ))
                    .unwrap();
                assert_same_rows(&serial, &parallel);
                assert_eq!(parallel.len(), 6);
                for (id, row) in parallel.iter().enumerate() {
                    assert_eq!(row.value["id"], id);
                    assert!(row.wire.is_some());
                }
            },
        );
    }

    #[derive(Default)]
    struct BlockingReads {
        started: Vec<u64>,
        released: bool,
    }

    // Also releases parked blocking workers if a test assertion unwinds.
    struct ReleaseReads(Arc<(Mutex<BlockingReads>, Condvar)>);

    impl Drop for ReleaseReads {
        fn drop(&mut self) {
            let (state, changed) = &*self.0;
            state.lock().unwrap().released = true;
            changed.notify_all();
        }
    }

    #[test]
    fn failed_streaming_shard_leaves_only_the_started_blocking_window() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::failed_streaming_shard_leaves_only_the_started_blocking_window"
            ),
            &[],
        ) {
            return;
        }
        let home = tempfile::tempdir().unwrap();
        let config = source(home.path(), &jsonl_shards(10), None);
        crate::dataset_huggingface_integration::hf_cache::with_hf_env(
            &[
                ("HF_HOME", home.path().to_str().unwrap()),
                ("HF_HUB_OFFLINE", "1"),
            ],
            || {
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .unwrap();
                let state = Arc::new((Mutex::new(BlockingReads::default()), Condvar::new()));
                let release = ReleaseReads(state.clone());
                let observed = state.clone();
                let (completed, completions) = std::sync::mpsc::channel();
                let decoder: TypedRowDecoder = Arc::new(move |index, bytes| {
                    // Only gate the first row of each shard; both rows still decode.
                    if index != 0 {
                        return None;
                    }
                    let value: serde_json::Value = serde_json::from_slice(bytes).unwrap();
                    let id = value["id"].as_u64().unwrap();
                    let (state, changed) = &*observed;
                    let mut state = state.lock().unwrap();
                    state.started.push(id);
                    changed.notify_all();
                    if id == 0 {
                        let (state, _) = changed
                            .wait_timeout_while(state, Duration::from_secs(10), |state| {
                                state.started.len() < 8
                            })
                            .unwrap();
                        let started = state.started.len();
                        drop(state);
                        assert_eq!(started, 8, "the blocking reads must genuinely overlap");
                        panic!("private decoder failure");
                    }
                    let (state, wait) = changed
                        .wait_timeout_while(state, Duration::from_secs(10), |state| !state.released)
                        .unwrap();
                    assert!(!wait.timed_out(), "blocking read release watchdog");
                    drop(state);
                    completed.send(id).unwrap();
                    None
                });
                let result = runtime.block_on(
                    aiperf_workloads::dataset::huggingface::load_public_rows_typed(
                        &config, decoder,
                    ),
                );
                let before_release = state.0.lock().unwrap().started.clone();
                let completed_before_release = completions.try_recv();
                drop(release);
                let error = result.unwrap_err();
                assert!(matches!(error, DatasetError::TaskFailed { .. }));
                assert!(error.to_string().contains("train-00000-of-00010.jsonl"));
                assert!(!error.to_string().contains("private decoder failure"));
                assert_eq!(before_release.len(), 8);
                assert!(
                    completed_before_release.is_err(),
                    "load returns before blocking siblings finish"
                );
                let mut finished = (0..7)
                    .map(|_| completions.recv_timeout(Duration::from_secs(10)).unwrap())
                    .collect::<Vec<_>>();
                finished.sort();
                assert_eq!(finished, [2, 4, 6, 8, 10, 12, 14]);
                assert_eq!(
                    state.0.lock().unwrap().started.len(),
                    8,
                    "no tail shard starts after failure"
                );
            },
        );
    }
}
