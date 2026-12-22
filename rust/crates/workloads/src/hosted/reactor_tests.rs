// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The hosted reactor releases its `tokio` runtime without blocking.

use crate::hosted::reactor::OwnedRuntime;

/// An embedder's replay loop commonly runs under its own `tokio` runtime, so a
/// `HostedWorkload` is finished or dropped inside an async context. Dropping a
/// `tokio::runtime::Runtime` there panics, because shutdown would have to
/// block; the reactor must release its runtime in the background instead.
#[test]
fn dropping_the_hosted_runtime_inside_an_async_context_does_not_panic() {
    let host = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("build the host runtime");
    let hosted = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("build the hosted runtime");
    host.block_on(async move {
        drop(OwnedRuntime::new(hosted));
    });
}

/// A halt is a deadline at its own instant: a `Token` or `Terminal` stamped at
/// the halting step's instant is refused as `DeadlineTie` even with no clock
/// timer due, before any observation is applied. Otherwise the completion
/// would be recorded first and the halt could no longer cancel it.
#[test]
fn a_halt_ties_a_same_instant_token_or_terminal_like_a_due_timer() {
    use crate::hosted::reactor::refuse_deadline_ties;
    use crate::hosted::{
        ContractViolation, EmbedError, HaltCause, Observation, RequestId, SimInstant, StepInput,
        TerminalEcho, TerminalStatus, Usage,
    };

    let id = RequestId::from_uuid_bytes([1; 16]);
    let at = |ns| SimInstant::from_nanos(ns);
    let terminal = |ns| Observation::Terminal {
        id,
        at: at(ns),
        status: TerminalStatus::Completed,
        echo: TerminalEcho {
            arrival: at(0),
            input_tokens: 2,
        },
        usage: Usage::default(),
        cause: None,
    };
    let token = |ns| Observation::Token {
        id,
        at: at(ns),
        token_id: 7,
    };
    let halts = [
        HaltCause::VirtualTimeLimit { limit: at(10) },
        HaltCause::Host("stop".into()),
    ];
    for halt in halts {
        for (tied, kind) in [(terminal(10), "terminal"), (token(10), "token")] {
            let observations = [tied];
            let input = StepInput {
                now: at(10),
                observations: &observations,
                halt: Some(halt.clone()),
            };
            let error = refuse_deadline_ties(false, &input)
                .expect_err("a halt tied with an engine event must be refused");
            assert!(
                matches!(
                    error,
                    EmbedError::Contract(ContractViolation::DeadlineTie { kind: k, at: t, .. })
                        if k == kind && t == at(10)
                ),
                "{error:?}"
            );
        }
        // Earlier feedback is applied before the halt, as wakeup-first allows.
        let observations = [token(9), terminal(9)];
        let input = StepInput {
            now: at(10),
            observations: &observations,
            halt: Some(halt.clone()),
        };
        refuse_deadline_ties(false, &input).expect("feedback before the halt is accepted");
    }
    // Controls: without a halt or a due timer the same-instant event is truth,
    // and a due timer still refuses it as before.
    let observations = [terminal(10)];
    let input = StepInput {
        now: at(10),
        observations: &observations,
        halt: None,
    };
    refuse_deadline_ties(false, &input).expect("no deadline owns the instant");
    assert!(refuse_deadline_ties(true, &input).is_err());
}
