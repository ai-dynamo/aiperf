// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Generator canonical option declarations.
//!
//! The sweep and search generator options of `aiperf profile`: each expands into coordinates over
//! the declared `OptionPath`s it names before the operation stack runs, and never writes the
//! partial model directly.

use aiperf_core::canonical_options;

canonical_options! {
    owner = generator;
    options_root = crate::resolve::options;

    /// `--sweep-type`: Topology used when multiple CLI magic-list flags are passed together: 'grid' (default) or 'zip'.
    #[option(
        cli(
            long = "sweep-type",
            heading = "Sweeps and Search",
            order = 1,
            help = "Topology used when multiple CLI magic-list flags (--concurrency, --request-rate, --isl, --osl, ...) are passed together. 'grid' (default) takes the Cartesian product of all lists; 'zip' pairs them element-wise (all lists must have equal length, like the YAML `sweep: {type: zip}` block). Ignored when only one magic-list flag is set. With --config, rejected when the config file declares its own sweep or no magic-list flag is passed",
        ),
        expands_to = ["sweep"],
    )]
    sweep_type: String;

    /// `--parameter-sweep-cooldown-seconds`: Cooldown seconds between sweep variations (e.g. between --concurrency 10 and --concurrency 20).
    #[option(
        cli(
            long = "parameter-sweep-cooldown-seconds",
            heading = "Sweeps and Search",
            order = 2,
            help = "Cooldown seconds between sweep variations (e.g. between --concurrency 10 and --concurrency 20)",
        ),
        expands_to = ["sweep"],
    )]
    parameter_sweep_cooldown_seconds: f64;

    /// `--parameter-sweep-mode`: Execution order for sweep and multi-trial composition: repeated (trials outer, default) or independent.
    #[option(
        cli(
            long = "parameter-sweep-mode",
            heading = "Sweeps and Search",
            order = 3,
            help = "Execution order for sweep and multi-trial composition: repeated (trials outer, default) or independent",
        ),
        expands_to = ["sweep"],
    )]
    parameter_sweep_mode: String;

    /// `--parameter-sweep-same-seed`: Reuse the same random seed for every sweep variation.
    #[option(
        cli(
            long = "parameter-sweep-same-seed",
            negation = "no-parameter-sweep-same-seed",
            heading = "Sweeps and Search",
            order = 4,
            shape = switch,
            help = "Reuse the same random seed for every sweep variation",
        ),
        expands_to = ["sweep"],
    )]
    parameter_sweep_same_seed: bool;

    /// `--search-space`: Search dimension as PATH:LO,HI[:KIND]; repeatable.
    #[option(
        cli(
            long = "search-space",
            heading = "Sweeps and Search",
            order = 6,
            value_name = "PATH:LO,HI[:KIND]",
            shape = repeated,
            help = "Search dimension as PATH:LO,HI[:KIND]; repeatable",
        ),
        expands_to = ["sweep"],
    )]
    search_space: Vec<String>;

    /// `--search-metric`: Metric the adaptive search optimizes.
    #[option(
        cli(
            long = "search-metric",
            heading = "Sweeps and Search",
            order = 7,
            help = "Metric the adaptive search optimizes",
        ),
        expands_to = ["sweep"],
    )]
    search_metric: String;

    /// `--search-stat`: Statistic of the search metric to optimize (for example avg, p99).
    #[option(
        cli(
            long = "search-stat",
            heading = "Sweeps and Search",
            order = 8,
            help = "Statistic of the search metric to optimize (for example avg, p99)",
        ),
        expands_to = ["sweep"],
    )]
    search_stat: String;

    /// `--search-direction`: Optimization direction: minimize or maximize.
    #[option(
        cli(
            long = "search-direction",
            heading = "Sweeps and Search",
            order = 9,
            help = "Optimization direction: minimize or maximize",
        ),
        expands_to = ["sweep"],
    )]
    search_direction: String;

    /// `--search-max-iterations`: Maximum number of adaptive-search trials.
    #[option(
        cli(
            long = "search-max-iterations",
            heading = "Sweeps and Search",
            order = 10,
            help = "Maximum number of adaptive-search trials",
        ),
        expands_to = ["sweep"],
    )]
    search_max_iterations: u32;

    /// `--search-initial-points`: Number of initial random trials before model-based search.
    #[option(
        cli(
            long = "search-initial-points",
            heading = "Sweeps and Search",
            order = 11,
            help = "Number of initial random trials before model-based search",
        ),
        expands_to = ["sweep"],
    )]
    search_initial_points: u32;

    /// `--search-random-seed`: Random seed for the adaptive search planner.
    #[option(
        cli(
            long = "search-random-seed",
            heading = "Sweeps and Search",
            order = 12,
            help = "Random seed for the adaptive search planner",
        ),
        expands_to = ["sweep"],
    )]
    search_random_seed: u64;

    /// `--search-planner`: Adaptive search planner implementation.
    #[option(
        cli(
            long = "search-planner",
            heading = "Sweeps and Search",
            order = 13,
            help = "Adaptive search planner implementation",
        ),
        expands_to = ["sweep"],
    )]
    search_planner: String;

    /// `--optuna-sampler`: Optuna sampler for the search planner.
    #[option(
        cli(
            long = "optuna-sampler",
            heading = "Sweeps and Search",
            order = 14,
            help = "Optuna sampler for the search planner",
        ),
        expands_to = ["sweep"],
    )]
    optuna_sampler: String;

    /// `--optuna-acquisition`: Optuna acquisition function.
    #[option(
        cli(
            long = "optuna-acquisition",
            heading = "Sweeps and Search",
            order = 15,
            help = "Optuna acquisition function",
        ),
        expands_to = ["sweep"],
    )]
    optuna_acquisition: String;

    /// `--optuna-terminator`: Optuna terminator policy.
    #[option(
        cli(
            long = "optuna-terminator",
            heading = "Sweeps and Search",
            order = 16,
            help = "Optuna terminator policy",
        ),
        expands_to = ["sweep"],
    )]
    optuna_terminator: String;

    /// `--search-percentile-pooling`: Pooling policy for percentile stats across repeated trials.
    #[option(
        cli(
            long = "search-percentile-pooling",
            heading = "Sweeps and Search",
            order = 17,
            help = "Pooling policy for percentile stats across repeated trials",
        ),
        expands_to = ["sweep"],
    )]
    search_percentile_pooling: String;

    /// `--bo-constraint-mode`: Constraint handling mode for Bayesian optimization.
    #[option(
        cli(
            long = "bo-constraint-mode",
            heading = "Sweeps and Search",
            order = 18,
            help = "Constraint handling mode for Bayesian optimization",
        ),
        expands_to = ["sweep"],
    )]
    bo_constraint_mode: String;

    /// `--search-sla`: SLA constraint as METRIC:STAT:OP:THRESHOLD; repeatable.
    #[option(
        cli(
            long = "search-sla",
            heading = "Sweeps and Search",
            order = 19,
            value_name = "METRIC:STAT:OP:THRESHOLD",
            shape = repeated,
            help = "SLA constraint as METRIC:STAT:OP:THRESHOLD; repeatable",
        ),
        expands_to = ["benchmark.slos", "sweep"],
    )]
    search_sla: Vec<String>;

    /// `--search-sla-tier`: Named SLA tier as [LABEL:]FILTER[,FILTER...]; repeatable.
    #[option(
        cli(
            long = "search-sla-tier",
            heading = "Sweeps and Search",
            order = 20,
            value_name = "[LABEL:]FILTER[,FILTER...]",
            shape = repeated,
            help = "Named SLA tier as [LABEL:]FILTER[,FILTER...]; repeatable",
        ),
        expands_to = ["benchmark.slos", "sweep"],
    )]
    search_sla_tier: Vec<String>;

    /// `--search-recipe`: Compose typed static coordinates from a named search recipe.
    #[option(
        cli(
            long = "search-recipe",
            heading = "Sweeps and Search",
            order = 21,
            help = "Compose typed static coordinates from a named search recipe",
        ),
        expands_to = ["sweep", "benchmark.slos"],
    )]
    search_recipe: String;

    /// `--ttft-sla-ms`: Time-to-first-token SLA threshold in milliseconds.
    #[option(
        cli(
            long = "ttft-sla-ms",
            heading = "Sweeps and Search",
            order = 22,
            help = "Time-to-first-token SLA threshold in milliseconds",
        ),
        expands_to = ["benchmark.slos", "sweep"],
    )]
    ttft_sla_ms: f64;

    /// `--itl-sla-ms`: Inter-token latency SLA threshold in milliseconds.
    #[option(
        cli(
            long = "itl-sla-ms",
            heading = "Sweeps and Search",
            order = 23,
            help = "Inter-token latency SLA threshold in milliseconds",
        ),
        expands_to = ["benchmark.slos", "sweep"],
    )]
    itl_sla_ms: f64;

    /// `--tpot-sla-ms`: Time-per-output-token SLA threshold in milliseconds.
    #[option(
        cli(
            long = "tpot-sla-ms",
            heading = "Sweeps and Search",
            order = 24,
            help = "Time-per-output-token SLA threshold in milliseconds",
        ),
        expands_to = ["benchmark.slos", "sweep"],
    )]
    tpot_sla_ms: f64;

    /// `--e2e-sla-ms`: End-to-end request latency SLA threshold in milliseconds.
    #[option(
        cli(
            long = "e2e-sla-ms",
            heading = "Sweeps and Search",
            order = 25,
            help = "End-to-end request latency SLA threshold in milliseconds",
        ),
        expands_to = ["benchmark.slos", "sweep"],
    )]
    e2e_sla_ms: f64;

    /// `--error-rate-sla`: Maximum allowed request error rate (0-1).
    #[option(
        cli(
            long = "error-rate-sla",
            heading = "Sweeps and Search",
            order = 26,
            help = "Maximum allowed request error rate (0-1)",
        ),
        expands_to = ["benchmark.slos", "sweep"],
    )]
    error_rate_sla: f64;

    /// `--slo-attainment-fraction`: Required fraction of requests meeting the SLO thresholds.
    #[option(
        cli(
            long = "slo-attainment-fraction",
            heading = "Sweeps and Search",
            order = 27,
            help = "Required fraction of requests meeting the SLO thresholds",
        ),
        expands_to = ["benchmark.slos", "sweep"],
    )]
    slo_attainment_fraction: f64;

    /// `--search-style`: Search execution style [default: smooth_isotonic].
    #[option(
        cli(
            long = "search-style",
            heading = "Sweeps and Search",
            order = 28,
            help = "Search execution style [default: smooth_isotonic]",
        ),
        expands_to = ["sweep"],
    )]
    search_style: String;

    /// `--degradation-threshold`: Stop the adaptive search when the objective degrades beyond this fraction [default: 0.20].
    #[option(
        cli(
            long = "degradation-threshold",
            heading = "Sweeps and Search",
            order = 29,
            help = "Stop the adaptive search when the objective degrades beyond this fraction [default: 0.20]",
        ),
        expands_to = ["sweep"],
    )]
    degradation_threshold: f64;

    /// `--degradation-metric-tag`: Metric tag watched for degradation early-stopping.
    #[option(
        cli(
            long = "degradation-metric-tag",
            heading = "Sweeps and Search",
            order = 30,
            help = "Metric tag watched for degradation early-stopping",
        ),
        expands_to = ["sweep"],
    )]
    degradation_metric_tag: String;

    /// `--degradation-stat`: Statistic of the degradation metric to watch.
    #[option(
        cli(
            long = "degradation-stat",
            heading = "Sweeps and Search",
            order = 31,
            help = "Statistic of the degradation metric to watch",
        ),
        expands_to = ["sweep"],
    )]
    degradation_stat: String;

    /// `--isl-osl-pairs`: Comma-separated ISL:OSL pairs to sweep over.
    #[option(
        cli(
            long = "isl-osl-pairs",
            heading = "Sweeps and Search",
            order = 32,
            help = "Comma-separated ISL:OSL pairs to sweep over",
        ),
        expands_to = ["benchmark.dataset.prompts.isl", "benchmark.dataset.prompts.osl"],
    )]
    isl_osl_pairs: String;

    /// `--isl-min`: Lower bound of the input-length sweep range.
    #[option(
        cli(
            long = "isl-min",
            heading = "Sweeps and Search",
            order = 33,
            help = "Lower bound of the input-length sweep range",
        ),
        expands_to = ["benchmark.dataset.prompts.isl"],
    )]
    isl_min: u32;

    /// `--isl-max`: Upper bound of the input-length sweep range.
    #[option(
        cli(
            long = "isl-max",
            heading = "Sweeps and Search",
            order = 34,
            help = "Upper bound of the input-length sweep range",
        ),
        expands_to = ["benchmark.dataset.prompts.isl"],
    )]
    isl_max: u32;

    /// `--isl-steps`: Number of steps in the input-length sweep range.
    #[option(
        cli(
            long = "isl-steps",
            heading = "Sweeps and Search",
            order = 35,
            help = "Number of steps in the input-length sweep range",
        ),
        expands_to = ["benchmark.dataset.prompts.isl"],
    )]
    isl_steps: u32;

    /// `--concurrency-min`: Lower bound of the concurrency sweep range.
    #[option(
        cli(
            long = "concurrency-min",
            heading = "Sweeps and Search",
            order = 36,
            help = "Lower bound of the concurrency sweep range",
        ),
        expands_to = ["benchmark.phases[].concurrency"],
    )]
    concurrency_min: u32;

    /// `--concurrency-max`: Upper bound of the concurrency sweep range.
    #[option(
        cli(
            long = "concurrency-max",
            heading = "Sweeps and Search",
            order = 37,
            help = "Upper bound of the concurrency sweep range",
        ),
        expands_to = ["benchmark.phases[].concurrency"],
    )]
    concurrency_max: u32;

    /// `--concurrency-steps`: Number of steps in the concurrency sweep range.
    #[option(
        cli(
            long = "concurrency-steps",
            heading = "Sweeps and Search",
            order = 38,
            help = "Number of steps in the concurrency sweep range",
        ),
        expands_to = ["benchmark.phases[].concurrency"],
    )]
    concurrency_steps: u32;

    /// `--osl-min`: Lower bound of the output-length sweep range.
    #[option(
        cli(
            long = "osl-min",
            heading = "Sweeps and Search",
            order = 39,
            help = "Lower bound of the output-length sweep range",
        ),
        expands_to = ["benchmark.dataset.prompts.osl"],
    )]
    osl_min: u32;

    /// `--osl-max`: Upper bound of the output-length sweep range.
    #[option(
        cli(
            long = "osl-max",
            heading = "Sweeps and Search",
            order = 40,
            help = "Upper bound of the output-length sweep range",
        ),
        expands_to = ["benchmark.dataset.prompts.osl"],
    )]
    osl_max: u32;

    /// `--osl-steps`: Number of steps in the output-length sweep range.
    #[option(
        cli(
            long = "osl-steps",
            heading = "Sweeps and Search",
            order = 41,
            help = "Number of steps in the output-length sweep range",
        ),
        expands_to = ["benchmark.dataset.prompts.osl"],
    )]
    osl_steps: u32;

    /// `--variant`: Sweep variation as [NAME:]KEY=VALUE,...; repeatable.
    #[option(
        cli(
            long = "variant",
            heading = "Sweeps and Search",
            order = 42,
            value_name = "[NAME:]KEY=VALUE,...",
            shape = repeated,
            help = "Sweep variation as [NAME:]KEY=VALUE,...; repeatable",
        ),
        expands_to = ["sweep"],
    )]
    variant: Vec<String>;

    /// `--sweep-variant`: Additional sweep variation as [NAME:]KEY=VALUE,...; repeatable.
    #[option(
        cli(
            long = "sweep-variant",
            heading = "Sweeps and Search",
            order = 43,
            value_name = "[NAME:]KEY=VALUE,...",
            shape = repeated,
            help = "Additional sweep variation as [NAME:]KEY=VALUE,...; repeatable",
        ),
        expands_to = ["sweep"],
    )]
    sweep_variant: Vec<String>;
}
