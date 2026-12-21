// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Run entrypoint: drive one graph trace's DAG to completion through a
//! [`GraphSink`], returning its final channel snapshot.
//!
//! Live runs use the real ([`RealClock`](aiperf_core::clock::real_clock::RealClock)) driver so
//! completion-anchored firing gates see real dispatch latency; sim runs use the
//! ns-exact virtual driver.

use std::cell::RefCell;
use std::rc::Rc;

use crate::graph::errors::TraceError;
use crate::graph::executor::{ExecutorFlags, TraceExecutor, TraceResult};
use crate::graph::materialize::PromptMaterializer;
use crate::graph::sink::GraphSink;
use aiperf_core::clock::driver::drive_real;
use aiperf_core::clock::driver::drive_sim;
use aiperf_core::clock::sim_clock::SimClock;
use aiperf_core::model::exchange::wire::WireMessage;
use aiperf_core::model::graph::model::{GraphRecord, TraceRecord};

/// Which time base the run uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimeBase {
    /// Real wall-clock (ns `timerfd`); dispatches over the wire in real time.
    Wall,
    /// Virtual ns-exact time; timers cost nothing (fast, deterministic).
    Sim,
}

/// Drive one trace's DAG to completion and return its channel snapshot.
pub fn run_trace<M: WireMessage>(
    graph: Rc<GraphRecord>,
    trace: TraceRecord,
    materializer: Rc<dyn PromptMaterializer>,
    sink: Rc<dyn GraphSink<M>>,
    time_base: TimeBase,
) -> Result<TraceResult, TraceError> {
    // Fail fast on structural problems that would otherwise deadlock/hang.
    if let Some(err) = crate::graph::validate::validate(&graph).into_iter().next() {
        return Err(TraceError::Other(err.0));
    }

    if graph.state.values().any(|spec| spec.unused_output) {
        return Err(TraceError::Other(
            "run_trace requires observable outputs; unused_output channels are unsupported".into(),
        ));
    }

    let out: Rc<RefCell<Option<Result<TraceResult, TraceError>>>> = Rc::new(RefCell::new(None));

    let body = {
        let out = out.clone();
        move |handle: aiperf_core::clock::driver::Handle| async move {
            let built = TraceExecutor::new(
                graph,
                materializer,
                sink,
                handle.clone(),
                ExecutorFlags {
                    detect_stall: true,
                    ..ExecutorFlags::default()
                },
            )
            .and_then(|exec| {
                let ctx = exec.build_context(trace)?;
                Ok((exec, ctx))
            });
            match built {
                Ok((exec, ctx)) => {
                    exec.schedule_entries(&ctx);
                    handle.wait_idle().await;
                    let result = ctx
                        .abort
                        .borrow()
                        .clone()
                        .map(Err)
                        .unwrap_or_else(|| TraceExecutor::<M>::result(&ctx));
                    *out.borrow_mut() = Some(result);
                }
                Err(e) => *out.borrow_mut() = Some(Err(e)),
            }
        }
    };

    let outcome = match time_base {
        TimeBase::Wall => drive_real(aiperf_core::clock::real_clock::RealClock::new(), body),
        TimeBase::Sim => drive_sim(Rc::new(SimClock::new()), body),
    };

    out.borrow_mut().take().unwrap_or_else(|| {
        // The body never produced a result: on the Sim clock this is a detected
        // deadlock (a node parked on a channel that will never be written — e.g.
        // a self-dependency, or a producer unreachable from START). The Wall
        // clock cannot detect this and would hang, so untrusted graphs should be
        // dry-run on Sim first.
        if outcome.deadlocked {
            Err(TraceError::Other(
                "trace deadlocked: a node is waiting on a channel that is never written".into(),
            ))
        } else {
            Err(TraceError::Other("run produced no result".into()))
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::materialize::SegmentItemsMaterializer;
    use crate::graph::sink::EchoSink;
    use aiperf_core::model::exchange::wire::OpenAiChatMessage as Msg;
    use aiperf_core::model::graph::segment::intern_message;
    use aiperf_core::segment_store::{LayeredSegmentBuilder, SegmentStore};
    use serde_json::{Value, json};
    use std::sync::Arc;

    #[test]
    fn unused_output_result_plan_is_rejected_without_dispatch() {
        use crate::graph::materialize::GraphPrompt;
        use crate::graph::sink::GraphReply;
        use async_trait::async_trait;
        use std::cell::Cell;
        struct CountingSink(Rc<Cell<usize>>);
        #[async_trait(?Send)]
        impl GraphSink<Msg> for CountingSink {
            async fn dispatch(
                &self,
                _: &str,
                _: GraphPrompt,
                _: Option<usize>,
                _: &dyn Fn(),
            ) -> anyhow::Result<GraphReply<Msg>> {
                self.0.set(self.0.get() + 1);
                Ok(GraphReply::from_text("reply".into()))
            }
        }
        let mut graph: GraphRecord = serde_json::from_value(json!({
            "state": {"out": {"type":"messages", "reducer":"overwrite", "unused_output":true}},
            "nodes": {"n": {"output":"out"}},
            "edges": [
                {"edge_type":"static", "source":"START", "target":"n"},
                {"edge_type":"static", "source":"n", "target":"END"}
            ]
        }))
        .unwrap();
        let pool = LayeredSegmentBuilder::new();
        let mut programs = aiperf_core::segment_store::program::ProgramBuilder::new();
        let program = programs.node(None, &[], 0, 0, &pool).unwrap();
        Arc::make_mut(&mut graph.nodes)
            .get_mut("n")
            .unwrap()
            .as_llm_mut()
            .unwrap()
            .program = program;
        graph.programs = programs.finish();
        let materializer = Rc::new(SegmentItemsMaterializer::new(Arc::new(
            pool.freeze().unwrap(),
        )));
        let calls = Rc::new(Cell::new(0));
        for unused_output in [true, false] {
            Arc::make_mut(&mut graph.state)
                .get_mut("out")
                .unwrap()
                .unused_output = unused_output;
            let result = run_trace::<Msg>(
                Rc::new(graph.clone()),
                serde_json::from_value(json!({"id":"result-preflight"})).unwrap(),
                materializer.clone(),
                Rc::new(CountingSink(calls.clone())),
                TimeBase::Sim,
            );
            if unused_output {
                assert!(result.unwrap_err().to_string().contains("unused_output"));
                assert_eq!(calls.get(), 0);
            } else {
                assert!(result.is_ok());
                assert_eq!(calls.get(), 1);
            }
        }
    }

    // Two-node chain in which n1 splices n0's reply through the segment store.
    #[test]
    fn chain_flows_reply_into_successor_prompt() {
        let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::builtin();
        let mut store = LayeredSegmentBuilder::new();
        let n0_user = intern_message(&mut store, &Msg::new("user", "start"), &tokenizer).unwrap();
        let n1_user =
            intern_message(&mut store, &Msg::new("user", "continue"), &tokenizer).unwrap();
        use aiperf_core::segment_store::program::{ProgramBuilder, PromptItem, SpliceKey};
        let mut programs = ProgramBuilder::default();
        let first = programs
            .node(
                None,
                &[PromptItem::Seg((store).view(n0_user).unwrap())],
                0,
                0,
                &store,
            )
            .unwrap();
        let second = programs
            .node(
                None,
                &[
                    PromptItem::Splice(SpliceKey(0)),
                    PromptItem::Seg((store).view(n1_user).unwrap()),
                ],
                0,
                0,
                &store,
            )
            .unwrap();
        let materializer = Rc::new(SegmentItemsMaterializer::new(Arc::new(
            store.freeze().unwrap(),
        )));
        let sink = Rc::new(EchoSink);

        let mut graph: GraphRecord = serde_json::from_value(json!({
            "state": {
                "c0": {"type": "messages", "reducer": "add_messages"},
                "c1": {"type": "messages", "reducer": "add_messages"}
            },
            "nodes": {
                "n0": {"output": "c0", "program": first},
                "n1": {"output": "c1",
                       "inputs": [{"channel": "c0", "count": 1}],
                       "program": second}
            },
            "edges": [
                {"edge_type": "static", "source": "START", "target": "n0"},
                {"edge_type": "static", "source": "n0", "target": "n1"},
                {"edge_type": "static", "source": "n1", "target": "END"}
            ]
        }))
        .unwrap();

        graph.programs = programs.finish();
        graph.program_channels = Arc::new(vec!["c0".into()]);
        let trace: TraceRecord = serde_json::from_value(json!({"id": "t-1"})).unwrap();
        let result =
            run_trace::<Msg>(Rc::new(graph), trace, materializer, sink, TimeBase::Sim).unwrap();

        // n0's echoed reply landed on c0.
        let c0 = result.channels.get("c0").unwrap();
        let Some(Value::Array(c0_msgs)) = c0.as_value() else {
            panic!("c0 should hold assistant messages, got {c0:?}");
        };
        assert_eq!(c0_msgs.len(), 1);
        let n0_reply = c0_msgs[0]["content"].as_str().unwrap();
        assert!(
            n0_reply.contains("user"),
            "n0 reply echoes its user turn: {n0_reply}"
        );

        // n1's reply must reflect that it SAW n0's reply spliced before its turn.
        let c1 = result.channels.get("c1").unwrap();
        let Some(Value::Array(c1_msgs)) = c1.as_value() else {
            panic!("c1 should hold assistant messages");
        };
        let n1_reply = c1_msgs[0]["content"].as_str().unwrap();
        // EchoSink echoes the LAST message (n1's own user turn), proving n1 ran
        // after n0 with n0's reply present in its materialized prompt.
        assert!(n1_reply.contains("continue"), "n1 saw its turn: {n1_reply}");
        assert_eq!(
            serde_json::to_vec(&c0.as_value().unwrap()).unwrap(),
            br#"[{"role":"assistant","content":"[n0] <= {\"role\":\"user\",\"content\":\"start\"}"}]"#,
        );
        assert_eq!(
            serde_json::to_vec(&c1.as_value().unwrap()).unwrap(),
            br#"[{"role":"assistant","content":"[n1] <= {\"role\":\"user\",\"content\":\"continue\"}"}]"#,
        );
    }

    #[test]
    fn run_trace_refuses_non_finite_node_timing_before_execution() {
        let mut graph: GraphRecord = serde_json::from_value(json!({
            "state": {"out": {}},
            "nodes": {"node": {"output": "out"}},
            "edges": [{"source": "START", "target": "node"}]
        }))
        .expect("finite graph fixture");
        let Some(aiperf_core::model::graph::model::ExecutableGraphNode::Llm(node)) =
            Arc::make_mut(&mut graph.nodes).get_mut("node")
        else {
            panic!("fixture node must be LLM");
        };
        node.min_start_delay_us = Some(f64::NAN);

        let errors = crate::graph::validate::validate(&graph);
        assert_eq!(errors.len(), 1);
        assert!(
            errors[0]
                .to_string()
                .contains("min_start_delay_us must be finite")
        );

        let materializer = Rc::new(SegmentItemsMaterializer::new(Arc::new(
            aiperf_core::segment_store::LayeredSegmentStore::default(),
        )));
        let error = run_trace::<Msg>(
            Rc::new(graph),
            serde_json::from_value(json!({"id": "non-finite"})).expect("trace fixture"),
            materializer,
            Rc::new(EchoSink),
            TimeBase::Sim,
        )
        .expect_err("run trace must reject non-finite timing before execution");
        assert!(
            error
                .to_string()
                .contains("min_start_delay_us must be finite")
        );
    }
}
