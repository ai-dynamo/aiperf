// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Catalog snapshots belong to each trace, not the preparation instant.

use super::*;
use crate::graph::{
    materialize::{GraphPrompt, SegmentItemsMaterializer},
    sink::GraphReply,
};
use aiperf_core::model::exchange::wire::OpenAiChatMessage;
use aiperf_core::model::graph::model::{GraphRecord, GraphTracePlan};
use aiperf_core::segment_store::{SegmentStore, catalog::SegmentCatalog, program::PromptItem};
use serde_json::json;

struct RetiringSink {
    catalog: SegmentCatalog,
    layer: Cell<u32>,
    prompts: RefCell<Vec<serde_json::Value>>,
}
#[async_trait(?Send)]
impl GraphSink<OpenAiChatMessage> for RetiringSink {
    async fn dispatch(
        &self,
        _: &str,
        prompt: GraphPrompt,
        _: Option<usize>,
        first: &dyn Fn(),
    ) -> anyhow::Result<GraphReply<OpenAiChatMessage>> {
        // Simulate the source retiring the tree while its request still owns
        // the snapshot. Reads must remain valid until the trace releases it.
        self.catalog.remove_layer(self.layer.get())?;
        self.prompts
            .borrow_mut()
            .push(serde_json::from_slice(&prompt.message_array()?)?);
        first();
        Ok(GraphReply::from_text("done".into()))
    }
}

fn publish_trace(catalog: &SegmentCatalog, text: &str) -> (u32, GraphTraceProgram) {
    let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::builtin();
    let program = catalog
        .with_pair(|store, programs| {
            let message = aiperf_core::model::graph::segment::intern_message(
                store,
                &OpenAiChatMessage::user(text),
                &tokenizer,
            )
            .unwrap();
            let view = store.view(message).unwrap();
            programs
                .node(None, &[PromptItem::Seg(view)], 0, 0, store)
                .unwrap()
        })
        .unwrap();
    let layer = catalog.publish_layer().unwrap().unwrap();
    let programs = catalog
        .with_pair(|_, programs| Arc::new(programs.arena().clone()))
        .unwrap();
    let mut graph: GraphRecord = serde_json::from_value(json!({
        "state":{"reply":{"type":"messages","reducer":"overwrite"}},
        "nodes":{"n":{"output":"reply"}},
        "edges":[{"edge_type":"static","source":"START","target":"n"},{"edge_type":"static","source":"n","target":"END"}]
    })).unwrap();
    graph.programs = programs;
    Arc::make_mut(&mut graph.nodes)
        .get_mut("n")
        .unwrap()
        .as_llm_mut()
        .unwrap()
        .program = program;
    (
        layer,
        GraphTraceProgram::static_graph(GraphTracePlan {
            graph,
            trace: serde_json::from_value(json!({"id":text})).unwrap(),
            arrival_offset_ns: None,
        }),
    )
}

#[test]
fn each_trace_resnapshots_the_catalog_and_pins_a_retired_layer() {
    let catalog = SegmentCatalog::new();
    catalog
        .with_pair(|store, _| {
            store
                .intern_raw(br#"{"role":"system","content":"base"}"#)
                .unwrap()
        })
        .unwrap();
    catalog.seal_base().unwrap();
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let sink = Rc::new(RetiringSink {
        catalog: catalog.clone(),
        layer: Cell::new(0),
        prompts: RefCell::new(Vec::new()),
    });
    let backend = LocalGraphTraceExecutionBackend::new(
        clock.clone(),
        Rc::new(SegmentItemsMaterializer::new(Arc::new(
            aiperf_core::segment_store::LayeredSegmentStore::default(),
        ))),
        sink.clone(),
    )
    .with_catalog(catalog.clone())
    .with_node_failure(Rc::new(crate::graph::policy::AbortTraceNodeFailurePolicy));
    aiperf_core::clock::drive_sim_body(clock, async {
        for text in ["first tree", "second tree"] {
            let (layer, trace) = publish_trace(&catalog, text);
            sink.layer.set(layer);
            backend.execute_trace(trace, None).await.unwrap();
        }
    });
    assert_eq!(
        *sink.prompts.borrow(),
        vec![
            json!([{"role":"user","content":"first tree"}]),
            json!([{"role":"user","content":"second tree"}])
        ]
    );
}
