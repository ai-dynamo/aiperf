// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A channel-backed event source: the test drives informer events
//! explicitly, in order, against the real engine dispatch loop.

use std::cell::RefCell;
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;

use aiperf_kube::operator::engine::watch::{EventSource, InformerEvent, SourceEnd};
use tokio::sync::mpsc;

/// Forwards channel events as informer output until shutdown.
pub struct ChannelEventSource {
    rx: RefCell<Option<mpsc::UnboundedReceiver<InformerEvent>>>,
}

impl ChannelEventSource {
    /// The receiving half of a channel the test writes into.
    #[must_use]
    pub fn new(rx: mpsc::UnboundedReceiver<InformerEvent>) -> Rc<Self> {
        Rc::new(Self {
            rx: RefCell::new(Some(rx)),
        })
    }
}

impl EventSource for ChannelEventSource {
    fn run(
        self: Rc<Self>,
        out: mpsc::Sender<InformerEvent>,
        shutdown: Pin<Box<dyn Future<Output = ()>>>,
    ) -> Pin<Box<dyn Future<Output = SourceEnd>>> {
        let mut rx = self.rx.borrow_mut().take();
        Box::pin(async move {
            let Some(rx) = rx.take() else {
                return SourceEnd::Ended;
            };
            let mut rx = rx;
            tokio::pin!(shutdown);
            loop {
                tokio::select! {
                    () = &mut shutdown => return SourceEnd::Shutdown,
                    event = rx.recv() => {
                        let Some(event) = event else { return SourceEnd::Ended };
                        // A full engine channel backpressures this source,
                        // exactly like the production informer's watch read.
                        if out.send(event).await.is_err() {
                            return SourceEnd::Ended;
                        }
                    }
                }
            }
        })
    }
}
