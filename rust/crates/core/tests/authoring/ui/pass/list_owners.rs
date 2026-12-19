// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Both list owners decode YAML, emit selected CLI operations, fold partial
//! items, and invert their CLI layer without importing generated-code helpers.

#![allow(dead_code)]

mod canonical_plan {
    #[derive(Clone, Debug)]
    pub(crate) enum PhaseSelector {
        Role(aiperf_core::config::model::phase::PhaseRole),
    }
    #[derive(Clone, Debug)]
    pub(crate) enum DatasetSelector {
        Only,
    }
    #[derive(Clone, Debug)]
    pub(crate) struct SelectedPhaseField {
        pub(crate) selector: PhaseSelector,
        pub(crate) field: crate::phase::PhaseField,
        pub(crate) spelling: &'static str,
    }
    #[derive(Clone, Debug)]
    pub(crate) struct SelectedDatasetField {
        pub(crate) selector: DatasetSelector,
        pub(crate) field: crate::dataset::DatasetField,
        pub(crate) spelling: &'static str,
    }
    #[derive(Clone, Debug)]
    pub(crate) enum CanonicalOverlay {
        PhaseField(SelectedPhaseField),
        DatasetField(SelectedDatasetField),
    }
}

mod phase {
    aiperf_core::canonical_options! {
        owner = phase;

        #[option(
            cli(long = "requests", selector = profiling, help = "Request limit"),
            yaml(canonical = "requests"),
            validate = validate_count,
            absence = derived(PhaseKnobs::collect),
            auto = forbidden,
        )]
        requests: u64;
    }

    fn validate_count(value: &u64) -> anyhow::Result<()> {
        anyhow::ensure!(*value > 0, "positive count required");
        Ok(())
    }
    struct PhaseKnobs;
    impl PhaseKnobs {
        fn collect<'a>(_: impl IntoIterator<Item = &'a PartialPhase>) {}
    }
}

mod dataset {
    aiperf_core::canonical_options! {
        owner = dataset;
        defaults(validate = reject, absence = derived(lower), auto = forbidden);

        #[option(
            cli(long = "prefix", selector = only, help = "Prompt prefix"),
            yaml(canonical = "promptPrefix"),
            validate = accept,
        )]
        prefix: String;

        #[option(yaml(canonical = "label"))]
        label: String;
    }

    fn accept(_: &String) -> anyhow::Result<()> {
        Ok(())
    }
    fn reject(_: &String) -> anyhow::Result<()> {
        anyhow::bail!("option override must win")
    }
    fn lower() {}
}

fn main() {
    use aiperf_core::config::authoring::value::AuthoredValue;
    struct Cli {
        phase: phase::CanonicalPhaseArgs,
        dataset: dataset::CanonicalDatasetArgs,
    }

    let mut phase = phase::PartialPhase::default();
    let yaml: phase::CanonicalPhaseYaml = serde_json::from_str(r#"{"requests":7}"#).unwrap();
    yaml.apply(&mut phase).unwrap();
    assert_eq!(phase.requests, AuthoredValue::Explicit(7));
    assert_eq!(phase.cli_args().requests, Some(7));
    let invalid: phase::CanonicalPhaseYaml = serde_json::from_str(r#"{"requests":0}"#).unwrap();
    assert!(invalid.apply(&mut phase).is_err());

    let mut dataset = dataset::PartialDataset::default();
    let yaml: dataset::CanonicalDatasetYaml =
        serde_json::from_str(r#"{"prompt_prefix":"hello"}"#).unwrap();
    yaml.apply(&mut dataset).unwrap();
    assert_eq!(dataset.prefix.explicit().map(String::as_str), Some("hello"));
    assert_eq!(dataset.cli_args().prefix.as_deref(), Some("hello"));

    let inherited: dataset::CanonicalDatasetYaml =
        serde_json::from_str(r#"{"label":"rejected"}"#).unwrap();
    assert!(
        inherited.apply(&mut dataset).is_err(),
        "the unoverridden owner validator is inherited"
    );

    let args = Cli {
        phase: aiperf_core::config::authoring::cli::test_args::parse(&["--requests", "9"])
            .expect("bind the phase fragment"),
        dataset: aiperf_core::config::authoring::cli::test_args::parse(&["--prefix", "world"])
            .expect("bind the dataset fragment"),
    };
    for (_, overlay) in args
        .phase
        .overlays()
        .into_iter()
        .chain(args.dataset.overlays())
    {
        match overlay {
            canonical_plan::CanonicalOverlay::PhaseField(selected) => {
                assert!(matches!(
                    selected.selector,
                    canonical_plan::PhaseSelector::Role(
                        aiperf_core::config::model::phase::PhaseRole::Profiling
                    )
                ));
                phase.apply(selected.field);
            }
            canonical_plan::CanonicalOverlay::DatasetField(selected) => {
                dataset.apply(selected.field)
            }
        }
    }
    assert_eq!(phase.cli_args().requests, Some(9));
    assert_eq!(dataset.cli_args().prefix.as_deref(), Some("world"));
    assert_eq!(
        phase::PHASE_CANONICAL_OPTIONS[0].cli.unwrap().selector,
        Some("@profiling")
    );
    assert_eq!(
        dataset::DATASET_CANONICAL_OPTIONS[0].path,
        "benchmark.datasets[].prompt_prefix"
    );
}
