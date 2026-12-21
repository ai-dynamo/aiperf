// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Effect-free task timing resolved before binding or execution.

/// Streamed original timing and provenance descriptions, never runtime authority.
pub mod program;

use crate::capture::run_config::EvalRunConfig;
use anyhow::{Result, anyhow};

/// Selects authored timeout precedence without materializing or binding a task.
pub fn authored_timeouts(
    package: &crate::source::import::HarborTaskPackage,
) -> (Option<std::time::Duration>, Option<std::time::Duration>) {
    let plan = package.execution_plan();
    let (agent_timeout, verifier_timeout) = package
        .timeouts()
        .map_or((None, None), |(agent, verifier)| {
            (Some(agent), Some(verifier))
        });
    (
        agent_timeout.or(plan.agent().timeout()),
        verifier_timeout.or(plan.verifier().phase().timeout()),
    )
}

/// The trial's Agent budget: the configured wall limit, else the task's
/// authored `[agent].timeout_sec`. With neither, the trial runs
/// without a wall deadline, matching Harbor's untimed agent; configured and
/// authored finite bounds stay exact, with authored timeout multipliers applied.
pub fn agent_allowance(
    config: &EvalRunConfig,
    authored_timeout: Option<std::time::Duration>,
) -> Result<Option<std::time::Duration>> {
    resolve_agent_allowance(
        config.agent.limits.wall_time_seconds,
        config.run.as_ref().and_then(|run| run.timeout_multipliers),
        authored_timeout,
    )
}

/// Resolves one Agent allowance from explicit authoring inputs without a run config.
/// The returned duration is shared unchanged by reference identity and execution.
pub fn resolve_agent_allowance(
    wall_time_seconds: Option<f64>,
    multipliers: Option<crate::capture::run_config::TimeoutMultipliers>,
    authored_timeout: Option<std::time::Duration>,
) -> Result<Option<std::time::Duration>> {
    let base = if let Some(seconds) = wall_time_seconds {
        Some(
            std::time::Duration::try_from_secs_f64(seconds)
                .map_err(|_| anyhow!("agent.limits.wall_time_seconds is out of range"))?,
        )
    } else {
        authored_timeout
    };
    base.map(|base| match multipliers {
        Some(multipliers) => Ok(multipliers.scale(base, multipliers.agent)?),
        None => Ok(base),
    })
    .transpose()
}

/// Records effective execution allowances for the original ordered selected members.
/// Verifier allowances come from the bound phase, whose multipliers are already applied.
pub fn reference_task_timing(
    wall_time_seconds: Option<f64>,
    multipliers: Option<crate::capture::run_config::TimeoutMultipliers>,
    tasks: &[&crate::execution::task::harbor::BoundHarborTask],
) -> Result<Vec<crate::model::wire::budget::ReferenceTaskTiming>> {
    use crate::model::wire::budget::{ReferenceTaskTiming, validate_reference_task_timing};
    if let Some(multipliers) = multipliers {
        multipliers.validate()?;
    }
    let timing = tasks
        .iter()
        .map(|task| {
            Ok(ReferenceTaskTiming {
                name: task.manifest.name.clone(),
                ordinal: task.manifest.ordinal,
                agent_allowance: resolve_agent_allowance(
                    wall_time_seconds,
                    multipliers,
                    task.manifest.agent_timeout,
                )?
                .map(Into::into),
                verifier_allowance: verifier_allowance(task.verifier_timeout()).into(),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    validate_reference_task_timing(
        &timing,
        tasks
            .iter()
            .map(|task| (task.manifest.ordinal, task.manifest.name.as_str())),
    )?;
    Ok(timing)
}

/// Binds every original program allowance without embedding per-step bulk in artifacts.
pub fn reference_program_timing(
    wall_time_seconds: Option<f64>,
    multipliers: Option<crate::capture::run_config::TimeoutMultipliers>,
    tasks: &[&crate::execution::task::harbor::BoundHarborTask],
) -> Result<Option<crate::model::wire::budget::ReferenceProgramTimingBinding>> {
    if let Some(multipliers) = multipliers {
        multipliers.validate()?;
    }
    let bits = multipliers
        .and_then(|value| value.agent.or(value.general))
        .map(f64::to_bits);
    digest_program_timing(tasks, bits, |task| {
        resolve_agent_allowance(wall_time_seconds, multipliers, task.manifest.agent_timeout)
    })
}

/// Resolves actual reference Agent work from the recorded exact scaling policy.
pub fn reference_program_agent_allowance(
    recorded: &crate::model::wire::budget::ReferenceProgramTimingBinding,
    override_budget: Option<std::time::Duration>,
    authored: Option<std::time::Duration>,
) -> Result<Option<std::time::Duration>> {
    let base = override_budget.or(authored);
    let Some(bits) = recorded.agent_multiplier_bits else {
        return Ok(base);
    };
    let multipliers = crate::capture::run_config::TimeoutMultipliers {
        agent: Some(f64::from_bits(bits)),
        ..Default::default()
    };
    multipliers.validate()?;
    base.map(|base| {
        multipliers
            .scale(base, multipliers.agent)
            .map_err(anyhow::Error::from)
    })
    .transpose()
}

/// Recomputes the actual ordered program binding under a recorded reference policy.
pub fn check_reference_program_timing(
    recorded: Option<&crate::model::wire::budget::ReferenceProgramTimingBinding>,
    override_budget: Option<std::time::Duration>,
    tasks: &[&crate::execution::task::harbor::BoundHarborTask],
) -> Result<()> {
    if let Some(recorded) = recorded {
        recorded.validate(tasks.len())?;
    }
    let actual = digest_program_timing(
        tasks,
        recorded.and_then(|value| value.agent_multiplier_bits),
        |task| {
            recorded.map_or(
                Ok(override_budget.or(task.manifest.agent_timeout)),
                |recorded| {
                    reference_program_agent_allowance(
                        recorded,
                        override_budget,
                        task.manifest.agent_timeout,
                    )
                },
            )
        },
    )?;
    if actual.as_ref() != recorded {
        return Err(anyhow!(
            "reference program timing differs from original prepared bindings"
        ));
    }
    Ok(())
}

fn digest_program_timing(
    tasks: &[&crate::execution::task::harbor::BoundHarborTask],
    agent_multiplier_bits: Option<u64>,
    mut allowance: impl FnMut(
        &crate::execution::task::harbor::BoundHarborTask,
    ) -> Result<Option<std::time::Duration>>,
) -> Result<Option<crate::model::wire::budget::ReferenceProgramTimingBinding>> {
    let mut digest = program::ReferenceProgramBindingHasher::default();
    let mut programs = 0;
    for (selection_index, task) in tasks.iter().enumerate() {
        if let Some(prepared) = task.prepared_program() {
            let imported = task
                .imported()
                .ok_or_else(|| anyhow!("original program source unavailable"))?;
            let plan = imported.package.live_execution_plan()?;
            let plan_sha256 = program::execution_plan_sha256(&plan);
            let strategy = plan
                .multi_step_reward_strategy()
                .ok_or_else(|| anyhow!("original program strategy unavailable"))?;
            if plan.steps().len() != prepared.bindings().len() {
                return Err(anyhow!("original program binding coverage differs"));
            }
            programs += 1;
            for (ordinal, (binding, step)) in
                prepared.bindings().iter().zip(plan.steps()).enumerate()
            {
                let timing = crate::model::wire::budget::ReferenceTaskTiming {
                    name: binding.manifest.name.clone(),
                    ordinal: binding.manifest.ordinal,
                    agent_allowance: allowance(binding)?.map(Into::into),
                    verifier_allowance: verifier_allowance(binding.verifier_timeout()).into(),
                };
                digest.push(&program::ReferenceProgramStepBinding::from_binding(
                    selection_index,
                    ordinal,
                    timing,
                    binding,
                    step,
                    strategy,
                    &plan_sha256,
                ))?;
            }
        }
    }
    Ok(digest.finish(programs, agent_multiplier_bits))
}

/// The verifier deadline when the task declares none.
const DEFAULT_VERIFIER_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(600);

/// Selects a scaled override without manufacturing an authored timeout.
/// Complete multiplier validation retains invalid unrelated-field refusal.
pub fn verifier_timeout_override(
    authored_timeout: Option<std::time::Duration>,
    multipliers: Option<crate::capture::run_config::TimeoutMultipliers>,
) -> std::result::Result<Option<std::time::Duration>, crate::capture::run_config::EvalRunConfigError>
{
    let Some(multipliers) = multipliers else {
        return Ok(None);
    };
    multipliers.validate()?;
    phase_timeout_override(
        verifier_allowance(authored_timeout),
        multipliers.verifier,
        multipliers,
    )
}

/// Applies the shared execution fallback after optional provenance resolution.
pub fn verifier_allowance(resolved_timeout: Option<std::time::Duration>) -> std::time::Duration {
    resolved_timeout.unwrap_or(DEFAULT_VERIFIER_TIMEOUT)
}

/// Selects authored Compose, advisory task, then the existing build fallback.
pub fn authored_build_timeout(
    compose_timeout: Option<std::time::Duration>,
    advisory_timeout: Option<std::time::Duration>,
) -> std::time::Duration {
    compose_timeout
        .or(advisory_timeout)
        .unwrap_or(std::time::Duration::from_secs(600))
}

/// Resolves an optional build override with complete multiplier validation.
pub fn environment_build_timeout_override(
    authored_timeout: Option<std::time::Duration>,
    multipliers: Option<crate::capture::run_config::TimeoutMultipliers>,
) -> std::result::Result<Option<std::time::Duration>, crate::capture::run_config::EvalRunConfigError>
{
    let Some(multipliers) = multipliers else {
        return Ok(None);
    };
    multipliers.validate()?;
    phase_timeout_override(
        authored_build_timeout(None, authored_timeout),
        multipliers.environment_build,
        multipliers,
    )
}

pub(crate) fn phase_timeout_override(
    base: std::time::Duration,
    phase: Option<f64>,
    multipliers: crate::capture::run_config::TimeoutMultipliers,
) -> std::result::Result<Option<std::time::Duration>, crate::capture::run_config::EvalRunConfigError>
{
    phase
        .or(multipliers.general)
        .map(|factor| multipliers.scale(base, Some(factor)))
        .transpose()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    #[test]
    fn agent_budget_scales_the_override_or_authored_base_once() {
        let mut authored_timeout = Some(Duration::from_secs(10));
        let mut config: EvalRunConfig = serde_json::from_value(serde_json::json!({
            "schema":"aiperf.eval/1", "dataset":{"kind":"instruction","instruction":"task"},
            "agent":{"kind":"native","preset":"echo"},
            "run":{"timeout_multipliers":{"general":2.0,"agent":3.0}}
        }))
        .unwrap();
        assert_eq!(
            agent_allowance(&config, authored_timeout).unwrap(),
            Some(Duration::from_secs(30))
        );
        config.agent.limits.wall_time_seconds = Some(20.0);
        assert_eq!(
            agent_allowance(&config, authored_timeout).unwrap(),
            Some(Duration::from_secs(60))
        );
        authored_timeout = None;
        assert_eq!(
            agent_allowance(&config, authored_timeout).unwrap(),
            Some(Duration::from_secs(60))
        );
        config.agent.limits.wall_time_seconds = None;
        assert_eq!(
            agent_allowance(&config, authored_timeout).unwrap(),
            None,
            "multipliers do not manufacture an absent Harbor deadline"
        );
        for factor in [0.0, -2.0] {
            config
                .run
                .as_mut()
                .unwrap()
                .timeout_multipliers
                .as_mut()
                .unwrap()
                .agent = Some(factor);
            assert_eq!(agent_allowance(&config, authored_timeout).unwrap(), None);
            authored_timeout = Some(Duration::from_secs(10));
            assert_eq!(
                agent_allowance(&config, authored_timeout).unwrap(),
                Some(Duration::ZERO)
            );
            authored_timeout = None;
        }
    }

    #[test]
    fn explicit_reference_allowance_preserves_original_scaling_controls() {
        let mut authored_timeout = Some(Duration::from_secs(10));
        let mut config: EvalRunConfig = serde_json::from_value(serde_json::json!({
            "schema":"aiperf.eval/1", "dataset":{"kind":"instruction","instruction":"task"},
            "agent":{"kind":"native","preset":"echo"},
            "run":{"timeout_multipliers":{"general":2.0,"agent":3.0}}
        }))
        .unwrap();
        assert_eq!(
            resolve_agent_allowance(
                config.agent.limits.wall_time_seconds,
                config.run.as_ref().and_then(|run| run.timeout_multipliers),
                authored_timeout
            )
            .unwrap(),
            Some(Duration::from_secs(30))
        );
        config.agent.limits.wall_time_seconds = Some(20.0);
        assert_eq!(
            resolve_agent_allowance(
                config.agent.limits.wall_time_seconds,
                config.run.as_ref().and_then(|run| run.timeout_multipliers),
                authored_timeout
            )
            .unwrap(),
            Some(Duration::from_secs(60))
        );
        authored_timeout = None;
        assert_eq!(
            resolve_agent_allowance(
                config.agent.limits.wall_time_seconds,
                config.run.as_ref().and_then(|run| run.timeout_multipliers),
                authored_timeout
            )
            .unwrap(),
            Some(Duration::from_secs(60))
        );
        config.agent.limits.wall_time_seconds = None;
        assert_eq!(
            resolve_agent_allowance(
                config.agent.limits.wall_time_seconds,
                config.run.as_ref().and_then(|run| run.timeout_multipliers),
                authored_timeout
            )
            .unwrap(),
            None,
            "multipliers do not manufacture an absent Harbor deadline"
        );
        for factor in [0.0, -2.0] {
            config
                .run
                .as_mut()
                .unwrap()
                .timeout_multipliers
                .as_mut()
                .unwrap()
                .agent = Some(factor);
            assert_eq!(
                resolve_agent_allowance(
                    config.agent.limits.wall_time_seconds,
                    config.run.as_ref().and_then(|run| run.timeout_multipliers),
                    authored_timeout
                )
                .unwrap(),
                None
            );
            authored_timeout = Some(Duration::from_secs(10));
            assert_eq!(
                resolve_agent_allowance(
                    config.agent.limits.wall_time_seconds,
                    config.run.as_ref().and_then(|run| run.timeout_multipliers),
                    authored_timeout
                )
                .unwrap(),
                Some(Duration::ZERO)
            );
            authored_timeout = None;
        }
    }
    use crate::capture::run_config::TimeoutMultipliers;
    #[test]
    fn verifier_overrides_preserve_absence_precedence_and_full_validation() {
        // Harbor c3cc0d2's phase-override precedence.
        let multipliers = TimeoutMultipliers {
            general: Some(2.0),
            agent: Some(3.0),
            verifier: Some(0.5),
            agent_setup: Some(4.0),
            environment_build: Some(5.0),
        };
        let base = std::time::Duration::from_secs(10);
        for (phase, seconds) in [
            (None, 20),
            (multipliers.agent, 30),
            (multipliers.verifier, 5),
            (multipliers.agent_setup, 40),
            (multipliers.environment_build, 50),
        ] {
            assert_eq!(
                phase_timeout_override(base, phase, multipliers)
                    .unwrap()
                    .unwrap(),
                std::time::Duration::from_secs(seconds)
            );
        }
        for authored in [None, Some(base)] {
            for multipliers in [
                None,
                Some(TimeoutMultipliers::default()),
                Some(TimeoutMultipliers {
                    agent: Some(3.0),
                    ..Default::default()
                }),
            ] {
                let override_timeout = verifier_timeout_override(authored, multipliers).unwrap();
                assert_eq!(override_timeout, None);
                assert_eq!(
                    verifier_allowance(override_timeout.or(authored)),
                    authored.unwrap_or(std::time::Duration::from_secs(600))
                );
            }
        }
        assert_eq!(
            verifier_timeout_override(
                None,
                Some(TimeoutMultipliers {
                    general: Some(2.0),
                    ..Default::default()
                })
            )
            .unwrap(),
            Some(std::time::Duration::from_secs(1200))
        );
        assert_eq!(
            verifier_timeout_override(
                Some(base),
                Some(TimeoutMultipliers {
                    general: Some(2.0),
                    verifier: Some(3.0),
                    ..Default::default()
                })
            )
            .unwrap(),
            Some(std::time::Duration::from_secs(30))
        );
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for multipliers in [
                TimeoutMultipliers {
                    agent: Some(value),
                    ..Default::default()
                },
                TimeoutMultipliers {
                    agent_setup: Some(value),
                    ..Default::default()
                },
                TimeoutMultipliers {
                    environment_build: Some(value),
                    ..Default::default()
                },
                TimeoutMultipliers {
                    general: Some(value),
                    verifier: Some(2.0),
                    ..Default::default()
                },
            ] {
                assert!(verifier_timeout_override(None, Some(multipliers)).is_err());
                assert!(verifier_timeout_override(Some(base), Some(multipliers)).is_err());
            }
        }
        assert!(
            verifier_timeout_override(
                Some(base),
                Some(TimeoutMultipliers {
                    general: Some(f64::MAX),
                    ..Default::default()
                })
            )
            .is_err()
        );
        assert!(
            verifier_timeout_override(
                Some(base),
                Some(TimeoutMultipliers {
                    general: Some(1e10),
                    ..Default::default()
                })
            )
            .is_ok()
        );
    }
    #[test]
    fn verifier_nonpositive_factors_preserve_explicit_zero() {
        // c3cc0d2 leaves the multiplier floats unconstrained and selects a
        // phase override by is-not-None.
        let base = std::time::Duration::from_secs(600);
        assert_eq!(verifier_allowance(Some(Duration::ZERO)), Duration::ZERO);
        for factor in [0.0, -0.0, -1.0, -f64::MAX] {
            let multipliers = TimeoutMultipliers {
                general: Some(factor),
                ..Default::default()
            };
            multipliers.validate().unwrap();
            assert_eq!(
                verifier_timeout_override(Some(base), Some(multipliers))
                    .unwrap()
                    .unwrap(),
                std::time::Duration::ZERO
            );
            assert_eq!(
                phase_timeout_override(base, Some(2.0), multipliers)
                    .unwrap()
                    .unwrap(),
                std::time::Duration::from_secs(1200)
            );
            let positive = TimeoutMultipliers {
                general: Some(2.0),
                ..Default::default()
            };
            assert_eq!(
                verifier_timeout_override(
                    Some(base),
                    Some(TimeoutMultipliers {
                        verifier: Some(factor),
                        ..positive
                    })
                )
                .unwrap()
                .unwrap(),
                std::time::Duration::ZERO,
                "zero/negative phase override replaces the positive general value"
            );
            serde_json::to_value(multipliers).expect("authored factor stays finite in artifacts");
        }
        assert_eq!(
            verifier_timeout_override(
                Some(base),
                Some(TimeoutMultipliers {
                    general: Some(1e-300),
                    ..Default::default()
                })
            )
            .unwrap()
            .unwrap(),
            std::time::Duration::ZERO,
            "sub-nanosecond positive budgets expire at available clock precision"
        );
    }

    #[test]
    fn environment_build_overrides_preserve_absence_precedence_and_full_validation() {
        // Harbor c3cc0d2's phase-override precedence.
        let multipliers = TimeoutMultipliers {
            general: Some(2.0),
            agent: Some(3.0),
            environment_build: Some(0.5),
            agent_setup: Some(4.0),
            verifier: Some(5.0),
        };
        let base = std::time::Duration::from_secs(10);
        assert_eq!(
            authored_build_timeout(Some(base), Some(std::time::Duration::from_secs(20))),
            base
        );
        assert_eq!(authored_build_timeout(None, Some(base)), base);
        assert_eq!(authored_build_timeout(Some(base), None), base);
        for (phase, seconds) in [
            (None, 20),
            (multipliers.agent, 30),
            (multipliers.environment_build, 5),
            (multipliers.agent_setup, 40),
            (multipliers.verifier, 50),
        ] {
            assert_eq!(
                phase_timeout_override(base, phase, multipliers)
                    .unwrap()
                    .unwrap(),
                std::time::Duration::from_secs(seconds)
            );
        }
        for authored in [None, Some(base)] {
            for multipliers in [
                None,
                Some(TimeoutMultipliers::default()),
                Some(TimeoutMultipliers {
                    agent: Some(3.0),
                    ..Default::default()
                }),
            ] {
                let override_timeout =
                    environment_build_timeout_override(authored, multipliers).unwrap();
                assert_eq!(override_timeout, None);
                assert_eq!(
                    authored_build_timeout(None, override_timeout.or(authored)),
                    authored.unwrap_or(std::time::Duration::from_secs(600))
                );
            }
        }
        assert_eq!(
            environment_build_timeout_override(
                None,
                Some(TimeoutMultipliers {
                    general: Some(2.0),
                    ..Default::default()
                })
            )
            .unwrap(),
            Some(std::time::Duration::from_secs(1200))
        );
        assert_eq!(
            environment_build_timeout_override(
                Some(base),
                Some(TimeoutMultipliers {
                    general: Some(2.0),
                    environment_build: Some(3.0),
                    ..Default::default()
                })
            )
            .unwrap(),
            Some(std::time::Duration::from_secs(30))
        );
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for multipliers in [
                TimeoutMultipliers {
                    agent: Some(value),
                    ..Default::default()
                },
                TimeoutMultipliers {
                    agent_setup: Some(value),
                    ..Default::default()
                },
                TimeoutMultipliers {
                    verifier: Some(value),
                    ..Default::default()
                },
                TimeoutMultipliers {
                    general: Some(value),
                    environment_build: Some(2.0),
                    ..Default::default()
                },
            ] {
                assert!(environment_build_timeout_override(None, Some(multipliers)).is_err());
                assert!(environment_build_timeout_override(Some(base), Some(multipliers)).is_err());
            }
        }
        assert!(
            environment_build_timeout_override(
                Some(base),
                Some(TimeoutMultipliers {
                    general: Some(f64::MAX),
                    ..Default::default()
                })
            )
            .is_err()
        );
        assert!(
            environment_build_timeout_override(
                Some(base),
                Some(TimeoutMultipliers {
                    general: Some(1e10),
                    ..Default::default()
                })
            )
            .is_ok()
        );
    }
    #[test]
    fn environment_build_nonpositive_factors_preserve_explicit_zero() {
        // c3cc0d2 leaves the multiplier floats unconstrained and selects a
        // phase override by is-not-None.
        let base = std::time::Duration::from_secs(600);
        assert_eq!(
            authored_build_timeout(None, Some(Duration::ZERO)),
            Duration::ZERO
        );
        for factor in [0.0, -0.0, -1.0, -f64::MAX] {
            let multipliers = TimeoutMultipliers {
                general: Some(factor),
                ..Default::default()
            };
            multipliers.validate().unwrap();
            assert_eq!(
                environment_build_timeout_override(Some(base), Some(multipliers))
                    .unwrap()
                    .unwrap(),
                std::time::Duration::ZERO
            );
            assert_eq!(
                phase_timeout_override(base, Some(2.0), multipliers)
                    .unwrap()
                    .unwrap(),
                std::time::Duration::from_secs(1200)
            );
            let positive = TimeoutMultipliers {
                general: Some(2.0),
                ..Default::default()
            };
            assert_eq!(
                environment_build_timeout_override(
                    Some(base),
                    Some(TimeoutMultipliers {
                        environment_build: Some(factor),
                        ..positive
                    })
                )
                .unwrap()
                .unwrap(),
                std::time::Duration::ZERO,
                "zero/negative phase override replaces the positive general value"
            );
            serde_json::to_value(multipliers).expect("authored factor stays finite in artifacts");
        }
        assert_eq!(
            environment_build_timeout_override(
                Some(base),
                Some(TimeoutMultipliers {
                    general: Some(1e-300),
                    ..Default::default()
                })
            )
            .unwrap()
            .unwrap(),
            std::time::Duration::ZERO,
            "sub-nanosecond positive budgets expire at available clock precision"
        );
    }
}
