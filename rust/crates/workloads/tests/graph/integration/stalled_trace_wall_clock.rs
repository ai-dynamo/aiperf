// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A deadlocked branch must fail the trace by name on a real clock.
//!
//! The wall clock cannot notice a sim-style deadlock: a barrier cycle beside a
//! completing branch leaves the parked nodes in flight forever, so the stall
//! detector must end the trace. Here the same graph runs through the
//! public static-trace placement on a `RealClock`; the trace must end with a
//! typed `stalled` error naming the exact parked nodes, with the completed
//! branch's two requests already issued. A wall-clock timeout turns a
//! regression into a slow failure instead of a hung test run.

use std::cell::Cell;
use std::rc::Rc;
use std::time::Duration;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::model::exchange::wire::OpenAiChatMessage;
use aiperf_core::model::graph::model::{GraphRecord, GraphTracePlan, LlmNode, TraceRecord};
use aiperf_core::model::metrics::Phase;
use aiperf_workloads::graph::errors::{StalledNode, TraceError};
use aiperf_workloads::graph::execution::LocalGraphTraceExecutionBackend;
use aiperf_workloads::graph::materialize::{GraphPrompt, PromptMaterializer};
use aiperf_workloads::graph::sink::{GraphReply, GraphSink, TraceSubphase};
use async_trait::async_trait;
use serde_json::json;

struct EmptyMaterializer;

impl PromptMaterializer for EmptyMaterializer {
    fn build(
        &self,
        _graph: &GraphRecord,
        _node: &LlmNode,
        _inputs: aiperf_workloads::graph::channel_store::ChannelSnapshot,
    ) -> Result<GraphPrompt, aiperf_workloads::dataset::DatasetError> {
        Ok(GraphPrompt::empty())
    }
}

struct CountingSink(Rc<Cell<usize>>);

#[async_trait(?Send)]
impl GraphSink<OpenAiChatMessage> for CountingSink {
    async fn dispatch(
        &self,
        _node_id: &str,
        _prompt: GraphPrompt,
        _max_tokens: Option<usize>,
        _on_first_token: &dyn Fn(),
    ) -> anyhow::Result<GraphReply<OpenAiChatMessage>> {
        self.0.set(self.0.get() + 1);
        Ok(GraphReply::from_text("reply".into()))
    }
}

/// `ok` and `a` complete; `c` parks on `b`'s completion (its dispatch source `a`
/// dispatched) and `b` parks on `c`'s output channel.
fn barrier_cycle_beside_a_completing_branch() -> GraphRecord {
    serde_json::from_value(json!({
        "state": {
            "ook": {"type": "messages", "reducer": "overwrite"},
            "oa": {"type": "messages", "reducer": "overwrite"},
            "ob": {"type": "messages", "reducer": "overwrite"},
            "oc": {"type": "messages", "reducer": "overwrite"}
        },
        "nodes": {
            "ok": {"output": "ook"},
            "a": {"output": "oa"},
            "b": {"output": "ob", "inputs": [{"channel": "oc", "count": 1}]},
            "c": {"output": "oc"}
        },
        "edges": [
            {"edge_type": "static", "source": "START", "target": "ok"},
            {"edge_type": "static", "source": "START", "target": "a"},
            {"edge_type": "static", "source": "START", "target": "b"},
            {"edge_type": "static", "source": "a", "target": "c",
             "delay_after_predecessor_start_us": 5.0},
            {"edge_type": "static", "source": "b", "target": "c"}
        ]
    }))
    .expect("valid graph record")
}

#[test]
fn a_stalled_trace_fails_by_name_on_the_wall_clock() {
    let clock: Rc<dyn Clock> = RealClock::new();
    let issued = Rc::new(Cell::new(0));
    let backend = LocalGraphTraceExecutionBackend::new(
        clock,
        Rc::new(EmptyMaterializer),
        Rc::new(CountingSink(issued.clone())),
    );
    let plan = GraphTracePlan {
        graph: barrier_cycle_beside_a_completing_branch(),
        trace: TraceRecord {
            id: "wall-stall".into(),
            graph_ref: None,
            initial_state: Default::default(),
        },
        arrival_offset_ns: Some(0),
    };

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("current-thread runtime");
    let result = tokio::task::LocalSet::new().block_on(&runtime, async {
        tokio::time::timeout(
            Duration::from_secs(60),
            backend.execute_static_trace(plan, Phase::Profiling, TraceSubphase::Profiling, None),
        )
        .await
    });

    let result = result.expect("a stalled trace must end, not hang: the stall detector failed");
    let error = result.expect_err("a stalled trace must fail, not complete or truncate");
    assert_eq!(
        error,
        TraceError::Stalled {
            trace_id: "wall-stall".into(),
            parked: vec![
                StalledNode {
                    node: "b".into(),
                    awaiting: vec!["channel \"oc\" (written by \"c\")".into()],
                },
                StalledNode {
                    node: "c".into(),
                    awaiting: vec!["completion of \"b\"".into()],
                },
            ],
            never_scheduled: vec![],
        }
    );
    assert_eq!(error.kind(), "stalled");
    assert_eq!(
        issued.get(),
        2,
        "`ok` and `a` issued their requests before the stall"
    );
}
