// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fake node-exporter Prometheus exposition, ported from the pinned oracle's
//! node-exporter faker default mix.
//!
//! Parity level is structural: same
//! metric families in the same order, same `# TYPE` declarations (including
//! the six `untyped` families and the one family with no `# TYPE` line at
//! all), same label sets, same histogram buckets and summary quantiles, and
//! per-scrape drift so derived stats are non-zero. Value *sequences* are not
//! byte-parity targets: the jitter RNG differs by configured backend and each
//! side scrapes at its own cadence. What this stub proves is that AIPerf's
//! node-exporter scrape pipeline sees the same wire shape as the oracle
//! emits; it does not reproduce a real node_exporter's ~336 families, and
//! cross-implementation sample values are not comparable beyond the
//! deterministic (non-jittered) ones.

use parking_lot::Mutex;

use aiperf_core::cpython_compat::repr::float_str;

/// One scalar sample: pre-rendered label string plus a value producer.
struct ScalarSample {
    labels: &'static str,
    value: ScalarValue,
}

/// Value producers for the deterministic (non-jittered) families. `Int`
/// mirrors oracle lambdas that return Python ints (rendered without a
/// decimal point); `Float` mirrors the `float`-typed ones.
enum ScalarValue {
    Int(fn(u64) -> i64),
    Float(fn(u64, &mut dyn FnMut(f64, f64) -> f64) -> f64),
}

/// One scalar family: gauge, counter, untyped, or the no-TYPE quirk.
struct ScalarFamily {
    name: &'static str,
    help: &'static str,
    /// `"gauge"`, `"counter"`, `"untyped"`, or `""` to omit the TYPE line.
    type_decl: &'static str,
    samples: &'static [ScalarSample],
}

/// Jitter backends, chosen once from the configured runtime RNG backend at
/// faker construction.
enum JitterRng {
    Python(Box<aiperf_core::rng::PythonMt19937>),
    Rust(aiperf_core::rng::RustRandomGenerator),
}

impl JitterRng {
    fn uniform(&mut self, low: f64, high: f64) -> f64 {
        let draw = match self {
            Self::Python(rng) => rng.random(),
            Self::Rust(rng) => rng.random(),
        };
        low + (high - low) * draw
    }
}

struct Inner {
    scrape_index: u64,
    rng: JitterRng,
}

/// Process-stateful faker: each `render()` advances the scrape index so
/// counters and random walks drift scrape to scrape.
pub struct NodeExporterFaker {
    inner: Mutex<Inner>,
}

impl NodeExporterFaker {
    /// Build the default-mix faker (oracle `NodeExporterFaker.default(seed=0)`).
    pub fn new() -> Self {
        let rng = match aiperf_core::rng::configured_runtime_rng_backend() {
            aiperf_core::rng::RuntimeRngBackend::Python => {
                JitterRng::Python(Box::new(aiperf_core::rng::PythonMt19937::from_u64_seed(0)))
            }
            aiperf_core::rng::RuntimeRngBackend::Rust => {
                JitterRng::Rust(aiperf_core::rng::RustRandomGenerator::from_seed(Some(0)))
            }
        };
        Self {
            inner: Mutex::new(Inner {
                scrape_index: 0,
                rng,
            }),
        }
    }

    /// Render the next scrape's exposition body and advance internal state.
    pub fn render(&self) -> String {
        let mut inner = self.inner.lock();
        let n = inner.scrape_index;
        let rng = &mut inner.rng;
        let mut out = String::with_capacity(2048);
        for family in FAMILIES {
            out.push_str(&format!("# HELP {} {}\n", family.name, family.help));
            if !family.type_decl.is_empty() {
                out.push_str(&format!("# TYPE {} {}\n", family.name, family.type_decl));
            }
            for sample in family.samples {
                out.push_str(family.name);
                out.push_str(sample.labels);
                out.push(' ');
                match sample.value {
                    ScalarValue::Int(f) => out.push_str(&format!("{}\n", f(n))),
                    ScalarValue::Float(f) => {
                        out.push_str(&float_str(f(n, &mut |lo, hi| rng.uniform(lo, hi))));
                        out.push('\n');
                    }
                }
            }
        }
        render_histogram(&mut out, n);
        render_summary(&mut out, n);
        inner.scrape_index += 1;
        out
    }
}

impl Default for NodeExporterFaker {
    fn default() -> Self {
        Self::new()
    }
}

/// The histogram family (`node_scrape_collector_duration_seconds`): bucket
/// values are Python ints in the oracle, the sum is a float, the count an int.
fn render_histogram(out: &mut String, n: u64) {
    const NAME: &str = "node_scrape_collector_duration_seconds";
    out.push_str(&format!(
        "# HELP {NAME} node_exporter: Duration of a collector scrape.\n# TYPE {NAME} histogram\n"
    ));
    let base = i64::try_from(n).unwrap_or(i64::MAX);
    for (le, value) in [
        ("0.001", 10 + base),
        ("0.01", 20 + base),
        ("0.1", 22 + base),
        ("+Inf", 22 + base),
    ] {
        out.push_str(&format!(
            "{NAME}_bucket{{collector=\"cpu\",le=\"{le}\"}} {value}\n"
        ));
    }
    let sum = 0.07 * (n + 1) as f64;
    out.push_str(&format!(
        "{NAME}_sum{{collector=\"cpu\"}} {}\n{NAME}_count{{collector=\"cpu\"}} {}\n",
        float_str(sum),
        22 + base
    ));
}

/// The summary family (`go_gc_duration_seconds`): AIPerf skips summaries, but
/// real exporters emit them, so the oracle keeps one in the mix.
fn render_summary(out: &mut String, n: u64) {
    const NAME: &str = "go_gc_duration_seconds";
    out.push_str(&format!(
        "# HELP {NAME} Garbage-collection pause durations.\n# TYPE {NAME} summary\n"
    ));
    for (quantile, value) in [("0.5", 0.000_015_f64), ("0.99", 0.000_18_f64)] {
        out.push_str(&format!(
            "{NAME}{{quantile=\"{quantile}\"}} {}\n",
            float_str(value)
        ));
    }
    out.push_str(&format!(
        "{NAME}_sum 0.0021\n{NAME}_count {}\n",
        float_str((n + 1) as f64)
    ));
}

const FAMILIES: &[ScalarFamily] = &[
    // ---- untyped (oracle lines 275-305) ----
    ScalarFamily {
        name: "node_netstat_Icmp_InErrors",
        help: "Statistic IcmpInErrors.",
        type_decl: "untyped",
        samples: &[ScalarSample {
            labels: "",
            value: ScalarValue::Float(|n, _| (n % 3) as f64),
        }],
    },
    ScalarFamily {
        name: "node_netstat_Icmp_InMsgs",
        help: "Statistic IcmpInMsgs.",
        type_decl: "untyped",
        samples: &[ScalarSample {
            labels: "",
            value: ScalarValue::Float(|n, _| 42.0 + n as f64),
        }],
    },
    ScalarFamily {
        name: "node_netstat_Tcp_InSegs",
        help: "Statistic TcpInSegs.",
        type_decl: "untyped",
        samples: &[ScalarSample {
            labels: "",
            value: ScalarValue::Float(|n, _| 1024.0 + (n * 7) as f64),
        }],
    },
    ScalarFamily {
        name: "node_netstat_Tcp_OutSegs",
        help: "Statistic TcpOutSegs.",
        type_decl: "untyped",
        samples: &[ScalarSample {
            labels: "",
            value: ScalarValue::Float(|n, _| 2048.0 + (n * 11) as f64),
        }],
    },
    ScalarFamily {
        name: "node_netstat_Tcp_RetransSegs",
        help: "Statistic TcpRetransSegs.",
        type_decl: "untyped",
        samples: &[ScalarSample {
            labels: "",
            value: ScalarValue::Float(|n, _| (n / 5) as f64),
        }],
    },
    ScalarFamily {
        name: "node_netstat_IpExt_InOctets",
        help: "Statistic IpExtInOctets.",
        type_decl: "untyped",
        samples: &[ScalarSample {
            labels: "",
            value: ScalarValue::Float(|n, jitter| {
                100_000.0 + (n * 1500) as f64 + jitter(-50.0, 50.0)
            }),
        }],
    },
    // Real-world quirk: family with no `# TYPE` line (parser treats as
    // untyped). Oracle omits the declaration via `omit_type_line=True`.
    ScalarFamily {
        name: "node_legacy_no_type_metric",
        help: "Demonstrates missing TYPE declaration (untyped fallback).",
        type_decl: "",
        samples: &[ScalarSample {
            labels: "",
            value: ScalarValue::Float(|n, _| n as f64 * 0.5),
        }],
    },
    // ---- gauges ----
    ScalarFamily {
        name: "node_load1",
        help: "1m load average.",
        type_decl: "gauge",
        samples: &[ScalarSample {
            labels: "",
            value: ScalarValue::Float(|n, jitter| 0.5 + (n % 7) as f64 * 0.1 + jitter(-0.05, 0.05)),
        }],
    },
    ScalarFamily {
        name: "node_load5",
        help: "5m load average.",
        type_decl: "gauge",
        samples: &[ScalarSample {
            labels: "",
            value: ScalarValue::Float(|n, jitter| {
                0.4 + (n % 11) as f64 * 0.07 + jitter(-0.04, 0.04)
            }),
        }],
    },
    ScalarFamily {
        name: "node_arp_entries",
        help: "ARP entries by device.",
        type_decl: "gauge",
        samples: &[
            // Oracle returns a Python int here (`10 + n % 5`): no decimal point.
            ScalarSample {
                labels: "{device=\"eth0\"}",
                value: ScalarValue::Int(|n| 10 + i64::try_from(n % 5).unwrap_or(4)),
            },
            ScalarSample {
                labels: "{device=\"lo\"}",
                value: ScalarValue::Float(|_, _| 1.0),
            },
        ],
    },
    ScalarFamily {
        name: "node_boot_time_seconds",
        help: "Node boot time, in unixtime.",
        type_decl: "gauge",
        samples: &[ScalarSample {
            labels: "",
            value: ScalarValue::Float(|_, _| 1_700_000_000.0),
        }],
    },
    // ---- counter ----
    ScalarFamily {
        name: "node_cpu_seconds_total",
        help: "Seconds the CPUs spent in each mode.",
        type_decl: "counter",
        samples: &[
            ScalarSample {
                labels: "{cpu=\"0\",mode=\"idle\"}",
                value: ScalarValue::Float(|n, _| 10_000.0 + n as f64 * 0.95),
            },
            ScalarSample {
                labels: "{cpu=\"0\",mode=\"user\"}",
                value: ScalarValue::Float(|n, _| 1_000.0 + n as f64 * 0.03),
            },
        ],
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn py_float_mirrors_python_repr_shapes() {
        assert_eq!(float_str(42.0), "42.0");
        assert_eq!(float_str(1.0), "1.0");
        assert_eq!(float_str(0.07), "0.07");
        assert_eq!(float_str(1_700_000_000.0), "1700000000.0");
        assert_eq!(float_str(0.000015), "1.5e-05");
        // 1.8e-4 is at Python repr's fixed-point boundary: no scientific form.
        assert_eq!(float_str(0.00018), "0.00018");
        assert_eq!(float_str(0.5), "0.5");
    }

    #[test]
    fn first_scrape_matches_the_oracles_deterministic_values() {
        // Oracle capture 2026-10-10 (scrape 0): every non-jittered sample.
        let out = NodeExporterFaker::new().render();
        for line in [
            "node_netstat_Icmp_InErrors 0.0",
            "node_netstat_Icmp_InMsgs 42.0",
            "node_netstat_Tcp_InSegs 1024.0",
            "node_netstat_Tcp_OutSegs 2048.0",
            "node_netstat_Tcp_RetransSegs 0.0",
            "node_legacy_no_type_metric 0.0",
            "node_arp_entries{device=\"eth0\"} 10",
            "node_arp_entries{device=\"lo\"} 1.0",
            "node_boot_time_seconds 1700000000.0",
            "node_cpu_seconds_total{cpu=\"0\",mode=\"idle\"} 10000.0",
            "node_cpu_seconds_total{cpu=\"0\",mode=\"user\"} 1000.0",
            "node_scrape_collector_duration_seconds_bucket{collector=\"cpu\",le=\"0.001\"} 10",
            "node_scrape_collector_duration_seconds_bucket{collector=\"cpu\",le=\"0.01\"} 20",
            "node_scrape_collector_duration_seconds_bucket{collector=\"cpu\",le=\"0.1\"} 22",
            "node_scrape_collector_duration_seconds_bucket{collector=\"cpu\",le=\"+Inf\"} 22",
            "node_scrape_collector_duration_seconds_sum{collector=\"cpu\"} 0.07",
            "node_scrape_collector_duration_seconds_count{collector=\"cpu\"} 22",
            "go_gc_duration_seconds{quantile=\"0.5\"} 1.5e-05",
            "go_gc_duration_seconds{quantile=\"0.99\"} 0.00018",
            "go_gc_duration_seconds_sum 0.0021",
            "go_gc_duration_seconds_count 1.0",
        ] {
            assert!(
                out.contains(line),
                "missing oracle line {line:?} in:\n{out}"
            );
        }
        // The no-TYPE quirk: HELP present, TYPE absent for the legacy family.
        assert!(out.contains("# HELP node_legacy_no_type_metric "));
        assert!(!out.contains("# TYPE node_legacy_no_type_metric"));
    }

    #[test]
    fn values_drift_between_scrapes() {
        let faker = NodeExporterFaker::new();
        let first = faker.render();
        let second = faker.render();
        assert!(first.contains("node_netstat_Icmp_InMsgs 42.0"));
        assert!(second.contains("node_netstat_Icmp_InMsgs 43.0"));
        assert!(second.contains("node_arp_entries{device=\"eth0\"} 11"));
        assert!(second.contains("go_gc_duration_seconds_count 2.0"));
        assert_ne!(first, second, "jittered families must drift per scrape");
    }

    #[test]
    fn family_order_and_type_declarations_match_the_oracle() {
        let out = NodeExporterFaker::new().render();
        let decls: Vec<&str> = out
            .lines()
            .filter(|line| line.starts_with("# TYPE"))
            .collect();
        assert_eq!(
            decls,
            vec![
                "# TYPE node_netstat_Icmp_InErrors untyped",
                "# TYPE node_netstat_Icmp_InMsgs untyped",
                "# TYPE node_netstat_Tcp_InSegs untyped",
                "# TYPE node_netstat_Tcp_OutSegs untyped",
                "# TYPE node_netstat_Tcp_RetransSegs untyped",
                "# TYPE node_netstat_IpExt_InOctets untyped",
                "# TYPE node_load1 gauge",
                "# TYPE node_load5 gauge",
                "# TYPE node_arp_entries gauge",
                "# TYPE node_boot_time_seconds gauge",
                "# TYPE node_cpu_seconds_total counter",
                "# TYPE node_scrape_collector_duration_seconds histogram",
                "# TYPE go_gc_duration_seconds summary",
            ],
            "the oracle's exact TYPE declaration sequence"
        );
    }
}
