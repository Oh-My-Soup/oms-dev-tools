//! Shared benchmark metrics (`ttft_ms`, `tps`, `score`) and bounded resource budgets (`CS-37`).

use std::{
    sync::atomic::{AtomicU64, AtomicUsize, Ordering},
    time::{Duration, Instant},
};

use serde::{Deserialize, Serialize};

use crate::{
    error::DevToolsError,
    num::{u64_to_f64, usize_to_f64, usize_to_u64_sat},
};

/// Monotonic elapsed-time source immune to wall-clock / NTP adjustments (`CS-51`, `CS-52`).
pub trait MonotonicClock: Send + Sync {
    /// Monotonically non-decreasing elapsed duration since this clock's fixed origin.
    fn elapsed(&self) -> Duration;

    /// Elapsed milliseconds since this clock's origin (saturating at `u64::MAX`).
    fn elapsed_ms(&self) -> u64 {
        u64::try_from(self.elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    /// Elapsed milliseconds with sub-millisecond floating-point precision.
    fn elapsed_ms_f64(&self) -> f64 {
        self.elapsed().as_secs_f64() * 1_000.0
    }
}

/// Process-local monotonic clock backed by [`Instant`].
#[derive(Debug, Clone)]
pub struct InstantMonotonicClock {
    origin: Instant,
}

impl InstantMonotonicClock {
    /// Capture the current [`Instant`] as the zero origin for subsequent readings.
    pub fn new() -> Self {
        Self {
            origin: Instant::now(),
        }
    }
}

impl Default for InstantMonotonicClock {
    fn default() -> Self {
        Self::new()
    }
}

impl MonotonicClock for InstantMonotonicClock {
    fn elapsed(&self) -> Duration {
        self.origin.elapsed()
    }
}

/// Deterministic controllable [`MonotonicClock`] for tests (`CS-51`, `CS-52`).
///
/// Advances strictly monotonically via [`Self::advance`] / [`Self::advance_ms`] and never
/// moves backward.
#[derive(Debug, Default)]
pub struct ManualMonotonicClock {
    elapsed_nanos: AtomicU64,
}

impl ManualMonotonicClock {
    /// Construct a manual monotonic clock starting at zero elapsed duration.
    pub const fn new() -> Self {
        Self {
            elapsed_nanos: AtomicU64::new(0),
        }
    }

    /// Advance the monotonic clock by `delta_ms` milliseconds (saturating at `u64::MAX` ns).
    pub fn advance_ms(&self, delta_ms: u64) {
        self.advance(Duration::from_millis(delta_ms));
    }

    /// Advance the monotonic clock by `delta` (saturating, never moving backward).
    pub fn advance(&self, delta: Duration) {
        let add_nanos = u64::try_from(delta.as_nanos()).unwrap_or(u64::MAX);
        let mut current = self.elapsed_nanos.load(Ordering::Acquire);
        loop {
            let next = current.saturating_add(add_nanos);
            match self.elapsed_nanos.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(observed) => current = observed,
            }
        }
    }
}

impl MonotonicClock for ManualMonotonicClock {
    fn elapsed(&self) -> Duration {
        Duration::from_nanos(self.elapsed_nanos.load(Ordering::Acquire))
    }
}

/// Default maximum concurrent provider requests per benchmark run.
pub const DEFAULT_BENCH_CONCURRENCY: usize = 4;

/// Hard cap on concurrent provider requests (`CS-37`).
pub const MAX_BENCH_CONCURRENCY: usize = 64;

/// Default maximum total provider requests permitted in one benchmark invocation.
pub const DEFAULT_BENCH_MAX_REQUESTS: usize = 256;

/// Hard cap on total provider requests per benchmark invocation (`CS-37`).
pub const MAX_BENCH_REQUESTS: usize = 1_024;

/// Default output token cap per benchmark request.
pub const DEFAULT_BENCH_MAX_OUTPUT_TOKENS: u32 = 512;

/// Hard cap on output tokens per benchmark request (`CS-37`).
pub const MAX_BENCH_OUTPUT_TOKENS: u32 = 16_384;

/// Default per-request deadline in milliseconds (60 seconds).
pub const DEFAULT_BENCH_TIMEOUT_MS: u64 = 60_000;

/// Hard cap on per-request deadline in milliseconds (10 minutes, `CS-37`).
pub const MAX_BENCH_TIMEOUT_MS: u64 = 600_000;

/// Default synthetic prefill payload byte size (32 KiB).
pub const DEFAULT_BENCH_MAX_PREFILL_BYTES: usize = 32 * 1024;

/// Conservative maximum UTF-8 bytes allowed per budgeted output token (`CS-37`).
pub const BENCH_BYTES_PER_OUTPUT_TOKEN: usize = 8;

/// Hard cap on synthetic prefill payload byte size (256 KiB, `CS-37`).
pub const MAX_BENCH_PREFILL_BYTES: usize = 256 * 1024;

/// Execution limits enforced fail-closed by every benchmark runner (`CS-37`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchBudget {
    pub max_concurrency: usize,
    pub max_requests: usize,
    pub max_output_tokens: u32,
    pub request_timeout_ms: u64,
    pub max_prefill_bytes: usize,
}

impl Default for BenchBudget {
    fn default() -> Self {
        Self {
            max_concurrency: DEFAULT_BENCH_CONCURRENCY,
            max_requests: DEFAULT_BENCH_MAX_REQUESTS,
            max_output_tokens: DEFAULT_BENCH_MAX_OUTPUT_TOKENS,
            request_timeout_ms: DEFAULT_BENCH_TIMEOUT_MS,
            max_prefill_bytes: DEFAULT_BENCH_MAX_PREFILL_BYTES,
        }
    }
}

impl BenchBudget {
    /// Maximum UTF-8 output bytes accepted per provider turn derived from `max_output_tokens`.
    pub fn max_output_bytes(&self) -> usize {
        usize::try_from(self.max_output_tokens)
            .unwrap_or(usize::MAX)
            .saturating_mul(BENCH_BYTES_PER_OUTPUT_TOKEN)
    }

    /// Validate every limit fail-closed (`CS-34`, `CS-37`).
    pub fn validate(&self) -> Result<(), DevToolsError> {
        if self.max_concurrency == 0 || self.max_concurrency > MAX_BENCH_CONCURRENCY {
            return Err(DevToolsError::InvalidConfig {
                field: "budget.max_concurrency",
                reason: format!("must be in 1..={MAX_BENCH_CONCURRENCY}"),
            });
        }
        if self.max_requests == 0 || self.max_requests > MAX_BENCH_REQUESTS {
            return Err(DevToolsError::InvalidConfig {
                field: "budget.max_requests",
                reason: format!("must be in 1..={MAX_BENCH_REQUESTS}"),
            });
        }
        if self.max_output_tokens == 0 || self.max_output_tokens > MAX_BENCH_OUTPUT_TOKENS {
            return Err(DevToolsError::InvalidConfig {
                field: "budget.max_output_tokens",
                reason: format!("must be in 1..={MAX_BENCH_OUTPUT_TOKENS}"),
            });
        }
        if self.request_timeout_ms == 0 || self.request_timeout_ms > MAX_BENCH_TIMEOUT_MS {
            return Err(DevToolsError::InvalidConfig {
                field: "budget.request_timeout_ms",
                reason: format!("must be in 1..={MAX_BENCH_TIMEOUT_MS}"),
            });
        }
        if self.max_prefill_bytes < 256 || self.max_prefill_bytes > MAX_BENCH_PREFILL_BYTES {
            return Err(DevToolsError::InvalidConfig {
                field: "budget.max_prefill_bytes",
                reason: format!("must be in 256..={MAX_BENCH_PREFILL_BYTES}"),
            });
        }
        Ok(())
    }
}

/// Atomic counter enforcing `dispatched <= max_requests` across concurrent benchmark tasks.
#[derive(Debug)]
pub(crate) struct RequestBudgetTracker {
    dispatched: AtomicUsize,
    max_requests: usize,
}

impl RequestBudgetTracker {
    pub(crate) const fn new(max_requests: usize) -> Self {
        Self {
            dispatched: AtomicUsize::new(0),
            max_requests,
        }
    }

    /// Reserve one provider request slot, failing closed when the budget is exhausted.
    pub(crate) fn try_reserve(&self) -> Result<usize, DevToolsError> {
        let mut current = self.dispatched.load(Ordering::Acquire);
        loop {
            let next = current
                .checked_add(1)
                .ok_or(DevToolsError::NumericOverflow {
                    context: "bench_request_budget",
                })?;
            if next > self.max_requests {
                return Err(DevToolsError::BudgetExceeded {
                    resource: "bench_requests",
                    observed: usize_to_u64_sat(next),
                    max: usize_to_u64_sat(self.max_requests),
                });
            }
            match self.dispatched.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Ok(next),
                Err(observed) => current = observed,
            }
        }
    }

    pub(crate) fn dispatched(&self) -> usize {
        self.dispatched.load(Ordering::Acquire)
    }
}

/// Nearest-rank quantile summary over a non-empty sample set.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MetricDistribution {
    pub mean: f64,
    pub min: f64,
    pub p50: f64,
    pub p95: f64,
    pub max: f64,
}

/// Compute nearest-rank distribution statistics over finite samples (`None` when empty).
pub fn compute_distribution(values: &[f64]) -> Option<MetricDistribution> {
    if values.is_empty() {
        return None;
    }
    let mut sorted: Vec<f64> = values
        .iter()
        .copied()
        .filter(|value| value.is_finite())
        .collect();
    if sorted.is_empty() {
        return None;
    }
    sorted.sort_by(f64::total_cmp);
    let sum: f64 = sorted.iter().copied().sum();
    let mean = sum / usize_to_f64(sorted.len());
    let min = sorted.first().copied().unwrap_or(0.0);
    let max = sorted.last().copied().unwrap_or(0.0);
    let p50 = nearest_rank_f64(&sorted, 50);
    let p95 = nearest_rank_f64(&sorted, 95);
    Some(MetricDistribution {
        mean,
        min,
        p50,
        p95,
        max,
    })
}

fn nearest_rank_f64(sorted: &[f64], percentile: usize) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let rank = sorted
        .len()
        .saturating_mul(percentile)
        .div_ceil(100)
        .saturating_sub(1);
    let idx = rank.min(sorted.len().saturating_sub(1));
    sorted.get(idx).copied().unwrap_or(0.0)
}

/// Unified benchmark metrics shared across all four benchmark suites.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchMetrics {
    /// Mean time-to-first-token in milliseconds across successful requests.
    pub ttft_ms: f64,
    /// Mean output tokens per second over total request duration across successful requests.
    pub tps: f64,
    /// Normalized quality or task score in `[0.0, 1.0]`.
    pub score: f64,
    /// Mean end-to-end request duration in milliseconds.
    pub duration_ms: f64,
    /// Mean output tokens per second over post-TTFT decode time.
    pub generation_tps: f64,
    /// Mean prompt tokens per second over TTFT.
    pub prefill_tps: f64,
    /// Aggregate prompt tokens processed (including cached prompt tokens).
    pub input_tokens: u64,
    /// Aggregate output tokens produced.
    pub output_tokens: u64,
    /// Number of successful provider requests.
    pub succeeded_requests: u32,
    /// Number of failed or timed-out provider requests.
    pub failed_requests: u32,
    /// Optional TTFT quantile distribution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttft_distribution: Option<MetricDistribution>,
    /// Optional TPS quantile distribution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tps_distribution: Option<MetricDistribution>,
    /// Optional duration quantile distribution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_distribution: Option<MetricDistribution>,
}

/// Raw timing and token sample collected from a single successful provider call.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TurnTelemetry {
    pub(crate) ttft_ms: f64,
    pub(crate) duration_ms: f64,
    pub(crate) input_tokens: u64,
    pub(crate) output_tokens: u64,
}

impl TurnTelemetry {
    pub(crate) fn tps(&self) -> f64 {
        if self.duration_ms > 0.0 {
            (u64_to_f64(self.output_tokens) * 1_000.0) / self.duration_ms
        } else {
            0.0
        }
    }

    pub(crate) fn generation_tps(&self) -> f64 {
        let decode_ms = (self.duration_ms - self.ttft_ms).max(0.0);
        if decode_ms > 0.0 {
            (u64_to_f64(self.output_tokens) * 1_000.0) / decode_ms
        } else {
            0.0
        }
    }

    pub(crate) fn prefill_tps(&self) -> f64 {
        if self.ttft_ms > 0.0 {
            (u64_to_f64(self.input_tokens) * 1_000.0) / self.ttft_ms
        } else {
            0.0
        }
    }
}

/// Aggregate raw turn telemetry samples and a task score into [`BenchMetrics`].
pub(crate) fn aggregate_bench_metrics(
    samples: &[TurnTelemetry],
    failed_requests: u32,
    score: f64,
) -> BenchMetrics {
    let ttfts: Vec<f64> = samples.iter().map(|sample| sample.ttft_ms).collect();
    let durations: Vec<f64> = samples.iter().map(|sample| sample.duration_ms).collect();
    let tps_values: Vec<f64> = samples.iter().map(TurnTelemetry::tps).collect();
    let gen_tps_values: Vec<f64> = samples.iter().map(TurnTelemetry::generation_tps).collect();
    let prefill_tps_values: Vec<f64> = samples.iter().map(TurnTelemetry::prefill_tps).collect();

    let ttft_distribution = compute_distribution(&ttfts);
    let tps_distribution = compute_distribution(&tps_values);
    let duration_distribution = compute_distribution(&durations);
    let generation_tps = compute_distribution(&gen_tps_values).map_or(0.0, |dist| dist.mean);
    let prefill_tps = compute_distribution(&prefill_tps_values).map_or(0.0, |dist| dist.mean);

    let input_tokens = samples
        .iter()
        .fold(0u64, |acc, sample| acc.saturating_add(sample.input_tokens));
    let output_tokens = samples
        .iter()
        .fold(0u64, |acc, sample| acc.saturating_add(sample.output_tokens));
    let succeeded_requests = u32::try_from(samples.len()).unwrap_or(u32::MAX);

    BenchMetrics {
        ttft_ms: ttft_distribution.map_or(0.0, |dist| dist.mean),
        tps: tps_distribution.map_or(0.0, |dist| dist.mean),
        score: if score.is_finite() {
            score.clamp(0.0, 1.0)
        } else {
            0.0
        },
        duration_ms: duration_distribution.map_or(0.0, |dist| dist.mean),
        generation_tps,
        prefill_tps,
        input_tokens,
        output_tokens,
        succeeded_requests,
        failed_requests,
        ttft_distribution,
        tps_distribution,
        duration_distribution,
    }
}
