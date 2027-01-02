// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The delegated child session seam: a
//! session opened with `ScheduledRuntime::open_child_session` stamps every
//! turn `TurnAccounting::DagChild` with its lineage, is admitted through the
//! DAG-child gate (the session cap does not apply to children), opens no
//! phase bracket, and its retirement releases its runtime state without
//! retiring anything from the root counters.

use std::cell::{Cell, RefCell};
use std::num::NonZeroU32;
use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::exchange::credit::IssuedCredit;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::credit::TurnAccounting;
use aiperf_core::model::exchange::credit::TurnEndpoint;
use aiperf_core::model::exchange::credit::TurnIssueRefusal;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::endpoint_models::EndpointKey;
use aiperf_core::model::exchange::measure::ModelResponseMetadata;
use aiperf_core::model::exchange::measure::RequestTrace;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
use aiperf_core::registry::registry_id::RegistryId as EndpointId;
use aiperf_workloads::multiturn::AuthoredTurn;
use aiperf_workloads::scheduling::scheduled::{TurnDispatcher, TurnLifecycleObserver};
use aiperf_workloads::scheduling::session::{SessionLineage, TurnWaitError};
use aiperf_workloads::timing::StopConfig;
use aiperf_workloads::timing::phase::{RetireError, RetireOutcome, SessionEnd, SessionRetirement};
use async_trait::async_trait;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

/// What the dispatcher saw of one turn.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Dispatched {
    session: String,
    accounting: TurnAccounting,
    agent_depth: u32,
    parent: Option<String>,
    root: Option<String>,
}

/// Settles every turn at once and records its accounting and lineage.
struct RecordingDispatcher {
    clock: Rc<dyn Clock>,
    seen: RefCell<Vec<Dispatched>>,
}

#[async_trait(?Send)]
impl TurnDispatcher for RecordingDispatcher {
    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        _on_first_token: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        self.seen.borrow_mut().push(Dispatched {
            session: turn.x_correlation_id.clone(),
            accounting: turn.accounting,
            agent_depth: turn.agent_depth,
            parent: turn.parent_correlation_id.clone(),
            root: turn.root_correlation_id.clone(),
        });
        let now = self.clock.now_ns();
        observer.on_admit(turn.uuid, now, 0);
        observer.on_terminal(turn.uuid, ReplayTerminalStatus::Completed);
        Ok(TurnDispatchOutcome {
            completion_error:
                aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
            chat_capture: None,
            start_ns: now,
            end_ns: now,
            last_content_ns: Some(now),
            terminal: ReplayTerminalStatus::Completed,
            response_text: String::new(),
            model_response: ModelResponseMetadata::default(),
            prompt_tokens: None,
            completion_tokens: None,
            http: RequestTrace::default(),
        })
    }
}

/// Counts the session-level lifecycle hooks the phase tracker would receive.
#[derive(Default)]
struct HookCounter {
    opened: Cell<u32>,
    retired: RefCell<Vec<String>>,
}

impl TurnLifecycleObserver for HookCounter {
    fn on_issue(&self, _turn: &TurnToSend) -> bool {
        true
    }

    fn on_first_token(&self, _uuid: Uuid) {}

    fn on_terminal(&self, _credit: &IssuedCredit, _outcome: &TurnDispatchOutcome) {}

    fn on_session_opened(&self) {
        self.opened.set(self.opened.get() + 1);
    }

    fn on_session_retired(
        &self,
        retirement: &SessionRetirement<'_>,
    ) -> Result<RetireOutcome, RetireError> {
        self.retired
            .borrow_mut()
            .push(retirement.session_id.to_owned());
        Ok(RetireOutcome::default())
    }
}

fn turn() -> AuthoredTurn {
    AuthoredTurn {
        endpoint: TurnEndpoint::Prepared(PreparedEndpointReference {
            key: EndpointKey::from_index(0),
            endpoint_id: EndpointId::new("chat").expect("chat endpoint id"),
        }),
        request_body: None,
        request_headers: aiperf_core::model::exchange::headers::HeaderList::new(),
        effective_model: None,
        input_length: 4,
        max_output_tokens: 8,
        is_streaming: true,
        response_capture: aiperf_core::model::exchange::transport::ResponseCapture::Auto,
    }
}

#[tokio::test(flavor = "current_thread")]
async fn a_child_session_rides_the_dag_child_arm_with_its_lineage() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let clock: Rc<dyn Clock> = std::rc::Rc::new(SimClock::new());
            let dispatcher = Rc::new(RecordingDispatcher {
                clock: clock.clone(),
                seen: RefCell::new(Vec::new()),
            });
            // One session allowed: a second ROOT session is refused, while a
            // DAG child (which inherits its parent's slot) is not.
            let runtime = aiperf_engine::kernel::native_measurement::native_scheduled_runtime(
                clock,
                0,
                dispatcher.clone(),
                StopConfig {
                    expected_num_sessions: Some(1),
                    ..StopConfig::default()
                },
                true,
                aiperf_workloads::timing::cancellation::Phase::Profiling,
            );
            let hooks = Rc::new(HookCounter::default());
            runtime.set_turn_lifecycle_observer(hooks.clone());
            let cancel = CancellationToken::new();

            let root = runtime.open_session(NonZeroU32::new(2).unwrap()).unwrap();
            runtime
                .issue_turn_and_wait(&root, turn(), &cancel, Box::new(|_| {}))
                .await
                .expect("the root's turn 0 settles");
            assert_eq!(runtime.total_session_turns(), 2);

            let child = runtime
                .open_child_session(
                    NonZeroU32::new(3).unwrap(),
                    SessionLineage {
                        parent_correlation_id: root.id().to_owned(),
                        root_correlation_id: root.id().to_owned(),
                        agent_depth: 1,
                    },
                )
                .unwrap();
            for _ in 0..2 {
                runtime
                    .issue_turn_and_wait(&child, turn(), &cancel, Box::new(|_| {}))
                    .await
                    .expect("a child turn passes the DAG-child gate past the session cap");
            }
            assert_eq!(
                runtime.total_session_turns(),
                2,
                "child turns add no planned session turns"
            );
            // An early close (2 of 3 issued) retires nothing from the root
            // counters and reaches no phase hook.
            child
                .close(SessionEnd::Finished)
                .await
                .expect("the child retires cleanly");
            assert_eq!(runtime.total_session_turns(), 2);
            assert_eq!(runtime.session_retire_errors(), 0);

            let second_root = runtime.open_session(NonZeroU32::new(1).unwrap()).unwrap();
            let second_root_id = second_root.id().to_owned();
            let root_id = root.id().to_owned();
            let refused = runtime
                .issue_turn_and_wait(&second_root, turn(), &cancel, Box::new(|_| {}))
                .await
                .expect_err("a second root session hits the session cap");
            assert_eq!(
                refused,
                TurnWaitError::Refused(TurnIssueRefusal::StopCondition)
            );
            second_root
                .close(SessionEnd::Finished)
                .await
                .expect("an unissued session retires as a no-op");

            runtime
                .issue_turn_and_wait(&root, turn(), &cancel, Box::new(|_| {}))
                .await
                .expect("the root's continuation settles");
            root.close(SessionEnd::Finished)
                .await
                .expect("the root retires full length");

            assert_eq!(
                hooks.opened.get(),
                2,
                "only root sessions open a phase bracket"
            );
            assert_eq!(
                *hooks.retired.borrow(),
                vec![second_root_id, root_id.clone()],
                "only root sessions reach the phase retirement hook"
            );
            let seen = dispatcher.seen.borrow();
            assert_eq!(seen.len(), 4);
            let root_turns: Vec<&Dispatched> =
                seen.iter().filter(|d| d.session == root_id).collect();
            assert_eq!(root_turns.len(), 2);
            for root_turn in &root_turns {
                assert_eq!(root_turn.accounting, TurnAccounting::Session);
                assert_eq!(root_turn.agent_depth, 0);
                assert_eq!(root_turn.parent, None);
                assert_eq!(root_turn.root, None);
            }
            let child_turns: Vec<&Dispatched> =
                seen.iter().filter(|d| d.session != root_id).collect();
            assert_eq!(child_turns.len(), 2);
            for child_turn in child_turns {
                assert_eq!(child_turn.accounting, TurnAccounting::DagChild);
                assert_eq!(child_turn.agent_depth, 1);
                assert_eq!(child_turn.parent.as_deref(), Some(root_id.as_str()));
                assert_eq!(child_turn.root.as_deref(), Some(root_id.as_str()));
            }
            assert_eq!(runtime.active_session_count(), 0);
        })
        .await;
}
