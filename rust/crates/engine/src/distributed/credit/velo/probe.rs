// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Timing-free access to the actual credit carriage and receipt owners.

use super::*;

/// The production bounded lane capacity, including unsigned calibration lanes.
pub const LANE_CAPACITY: usize = super::CREDIT_LANE_CAPACITY;

/// An observation of the actual conserved window charge.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct WindowCharge {
    /// Logical authority items still held by the window.
    pub items: u32,
    /// Sealed bytes still held by the window.
    pub bytes: u64,
    /// Messages still held by the window.
    pub messages: u32,
}

/// Borrowed access to the actual sender's conserved window.
#[derive(Clone, Copy)]
pub struct Window<'a>(&'a FlowWindow);

impl Window<'_> {
    /// Observe the actual charges and pending receipt count under their lock.
    pub fn census(&self) -> ([WindowCharge; 2], usize) {
        let (charges, pending) = self.0.census();
        (
            charges.map(|charge| WindowCharge {
                items: charge.items,
                bytes: charge.bytes,
                messages: charge.messages,
            }),
            pending,
        )
    }

    /// Observe actual settlement and abort notifications.
    pub fn changes(&self) -> Arc<tokio::sync::Notify> {
        self.0.changes()
    }

    /// Whether the real window has latched an integrity failure.
    pub fn is_aborted(&self) -> bool {
        self.0.is_aborted()
    }

    /// Delegate to the actual window's abort observation.
    pub async fn wait_for_abort(&self) {
        self.0.wait_for_abort().await;
    }
}

/// Integration-authored retry timing; this interface constructs no timer.
pub trait RetryTimer: Send + Sync {
    /// Return the fixture's explicitly driven retry future.
    fn sleep(
        &self,
        duration: std::time::Duration,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>>;
}

struct RetryTimerAdapter(Arc<dyn RetryTimer>);

impl super::RetryTimer for RetryTimerAdapter {
    fn sleep(
        &self,
        duration: std::time::Duration,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>> {
        self.0.sleep(duration)
    }
}

/// The actual endpoint-local hold used by the ordered-dispatch negative control.
#[derive(Debug, Default)]
pub struct CreditEventHold(Arc<super::CreditEventHold>);

impl CreditEventHold {
    /// The production handler's actual hold-entry notification.
    pub fn entered(&self) -> &tokio::sync::Notify {
        &self.0.entered
    }

    /// Release the same handler that reported entering its hold.
    pub fn release(&self) -> &tokio::sync::Notify {
        &self.0.release
    }
}

impl VeloCreditCommandSink {
    /// Construct the actual controller-side sender for admitted fixture peers.
    pub fn new_for_probe(velo: Arc<Velo>, guard: Arc<AdmittedSessionGuard>) -> Self {
        Self::new(velo, guard)
    }

    /// Observe an actually constructed Commands-direction window.
    pub fn command_window_for_probe(&self, group: u32) -> Option<Window<'_>> {
        Some(Window(self.windows.get(group as usize)?.get()?.as_ref()))
    }

    /// Observe the actual command window, including its absent ungranted state.
    pub fn command_window_census_for_probe(
        &self,
        group: u32,
    ) -> Option<([WindowCharge; 2], usize)> {
        self.command_window_for_probe(group)
            .map(|window| window.census())
    }

    /// Install only the integration-authored retry timing seam.
    pub fn set_retry_timer_for_probe(&mut self, timer: Arc<dyn RetryTimer>) {
        self.retry_timer = Arc::new(RetryTimerAdapter(timer));
    }
}

impl VeloWorkerGroupCreditClient {
    /// Transfer the actual lane into its independently owned command and event halves.
    #[must_use]
    pub fn split_for_probe(self) -> (VeloWorkerGroupCommandStream, Box<VeloWorkerGroupEventSink>) {
        self.split()
    }

    /// Bind the actual authenticated worker credit handlers.
    pub fn bind_for_probe(
        velo: Arc<Velo>,
        guard: Arc<AdmittedSessionGuard>,
    ) -> Result<Self, WorkerGroupTransportError> {
        Self::bind(velo, guard)
    }

    /// Observe the actual Events-direction window, not a fixture-side counter.
    pub fn event_window_for_probe(&self) -> Option<Window<'_>> {
        self.events
            .window
            .get()
            .map(|window| Window(window.as_ref()))
    }

    /// Author receipt loss on this endpoint's actual command ingress.
    pub fn dropped_receipts_for_probe(&self) -> &std::sync::atomic::AtomicUsize {
        &self.drop_receipt_hook
    }
}

impl VeloCreditEventSource {
    /// Hold this endpoint's actual authenticated ingress for ordering proof.
    pub fn install_event_hold_for_probe(&self, hold: &CreditEventHold) -> anyhow::Result<()> {
        self.event_hold_hook
            .set(hold.0.clone())
            .map_err(|_| anyhow::anyhow!("credit event hold already installed"))
    }

    /// Receive directly from the actual lossless queue and transfer its receipt.
    pub async fn recv_lossless_for_probe(
        &mut self,
    ) -> Option<Result<WorkerGroupCreditFrame, CreditProtocolError>> {
        self.receiver
            .recv()
            .await
            .map(|frame| frame.map(QueuedFrame::take))
    }

    /// Construct the canonical source over an unsigned calibration receiver.
    pub fn from_probe_receiver(
        receiver: FrameReceiver<WorkerGroupCreditFrame>,
        groups: usize,
    ) -> Self {
        Self::new(receiver.0, groups)
    }
}

/// Register the actual controller credit handler with ordinary ordered dispatch.
pub fn register_controller_credit_event_handler(
    velo: &Arc<Velo>,
    guard: Arc<AdmittedSessionGuard>,
) -> Result<VeloCreditEventSource, WorkerGroupTransportError> {
    super::register_controller_credit_event_handler(velo, guard)
}

/// Exercise the actual per-sender dispatch choice, including its negative control.
pub fn register_controller_credit_event_handler_with_dispatch(
    velo: &Arc<Velo>,
    guard: Arc<AdmittedSessionGuard>,
    is_spawn_control: bool,
) -> Result<VeloCreditEventSource, WorkerGroupTransportError> {
    super::register_controller_credit_event_handler_with_dispatch(velo, guard, is_spawn_control)
}

/// Submit through the production eager-capacity and raw AM ownership path.
pub async fn submit_raw(
    velo: &Velo,
    peer: PeerInfo,
    handler: &str,
    bytes: Bytes,
) -> Result<(), CreditTransportError> {
    super::submit_raw(velo, peer, handler, bytes).await
}

/// Observe the production effective eager capacity for this exact peer and handler.
pub fn eager_capacity(velo: &Velo, peer: &PeerInfo, handler: &str) -> usize {
    super::eager_capacity(velo, peer, handler)
}

/// Calculate the production admission-tightened encoding budget.
pub fn admitted_budget(
    velo: &Velo,
    guard: &AdmittedSessionGuard,
    peer: &PeerInfo,
    handler: &str,
    grant: Option<&DirectionBudget>,
) -> Result<EagerBudget, CreditTransportError> {
    super::admitted_budget(velo, guard, peer, handler, grant)
}

/// The actual bounded inbound sender used by unsigned calibration handlers.
pub struct FrameSender<T>(mpsc::Sender<Inbound<T>>);

impl<T> Clone for FrameSender<T> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

/// The actual inbound queue, retaining canonical dequeue ownership.
pub struct FrameReceiver<T>(mpsc::Receiver<Inbound<T>>);

impl<T> FrameReceiver<T> {
    /// Receive and transfer the actual queued frame's ownership.
    pub async fn recv(&mut self) -> Option<Result<T, CreditProtocolError>> {
        self.0
            .recv()
            .await
            .map(|frame| frame.map(QueuedFrame::take))
    }
}

/// Construct the same bounded queue used by production credit handlers.
pub fn frame_channel<T>(capacity: usize) -> (FrameSender<T>, FrameReceiver<T>) {
    let (sender, receiver) = mpsc::channel(capacity);
    (FrameSender(sender), FrameReceiver(receiver))
}

/// Forward an explicitly unsigned calibration frame through the real queue owner.
pub async fn forward_unreceipted<T>(
    sender: &FrameSender<T>,
    item: Result<T, CreditProtocolError>,
    lane: &'static str,
) -> bool {
    super::forward(&sender.0, item, lane, None).await
}
