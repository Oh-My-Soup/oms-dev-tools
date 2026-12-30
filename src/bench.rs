//! Model benchmarking suites executed over [`oms_sdk::Provider`] with strict concurrency,
//! token, deadline, and request budgets (`CS-19`, `CS-37`).
//!
//! Includes:
//! - [`ThroughputBenchRunner`]: chat, prefill, generation, and mixed throughput measurement.
//! - [`IfBenchRunner`]: multi-turn character-array instruction-following benchmark.
//! - [`WmBenchRunner`]: exponential-doubling and bisection working-memory span benchmark.
//! - [`SizeBenchRunner`]: stratified factual and verbatim parameter-capacity benchmark.

pub mod execution;
pub mod if_bench;
pub mod metrics;
pub mod size_bench;
pub mod throughput;
pub mod wm_bench;

pub use self::{
    if_bench::{
        CAT_PLACEMENTS, CatPlacement, DEFAULT_NYA_MAX, IfAction, IfBenchConfig, IfBenchFailureKind,
        IfBenchReport, IfBenchRunner, IfBenchTurnRecord, MAX_ARRAY_LENGTH, MIN_ARRAY_LENGTH,
        TurnAssessment, TurnPrompt, apply_actions, assess_response, build_system_prompt,
        build_turn_prompt, encode_action, initial_array, make_actions,
    },
    metrics::{
        BenchBudget, BenchMetrics, DEFAULT_BENCH_CONCURRENCY, DEFAULT_BENCH_MAX_OUTPUT_TOKENS,
        DEFAULT_BENCH_MAX_PREFILL_BYTES, DEFAULT_BENCH_MAX_REQUESTS, DEFAULT_BENCH_TIMEOUT_MS,
        InstantMonotonicClock, MAX_BENCH_CONCURRENCY, MAX_BENCH_OUTPUT_TOKENS,
        MAX_BENCH_PREFILL_BYTES, MAX_BENCH_REQUESTS, MAX_BENCH_TIMEOUT_MS, ManualMonotonicClock,
        MetricDistribution, MonotonicClock, compute_distribution,
    },
    size_bench::{
        CorpusProfile, FactProbe, FactProbeOutcome, LogLinearCalibration, SizeBenchConfig,
        SizeBenchEstimate, SizeBenchReport, SizeBenchRunner, SizeBenchSummary, VerbatimProbe,
        VerbatimProbeOutcome, combined_calibration, dense_calibration, format_param_count,
        format_tier_sparkline, load_embedded_probes, moe_calibration, parse_fact_year,
        parse_verbatim_word, predict_billions, score_fact_probe, score_verbatim_probe,
        summarize_size_bench, verbatim_calibration,
    },
    throughput::{
        ThroughputBenchConfig, ThroughputBenchReport, ThroughputBenchRunner,
        ThroughputChallengeKind, ThroughputProfile, ThroughputRunRecord,
    },
    wm_bench::{
        RetrievalMode, SearchStage, WmBenchAttempt, WmBenchCase, WmBenchConfig, WmBenchEstimate,
        WmBenchReference, WmBenchReport, WmBenchResult, WmBenchRunner, WmBenchScore,
        doubling_rungs, format_reference_comparison, make_wm_bench_case, open_model_references,
        score_wm_bench_reply,
    },
};
